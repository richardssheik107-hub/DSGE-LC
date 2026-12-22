"""Portable invariants and a separate full enumeration from licensed audit tables."""
import itertools
import math
import unittest
from pathlib import Path

import numpy as np

from scripts.lc_evidence import quote_alignment as qa
from scripts.lc_evidence.record import digest, read, rows


def replay_private(folder):
    """Re-evaluate all 2**21 choices for one session of cash-price staleness.
    Reconstruct end points independently, without the two-state recurrence.
    """
    folder = Path(folder)
    audit = read(folder/'audit.json')
    for key,sha in audit['local_sha256'].items():
        if digest(folder/key)!=sha:
            raise ValueError('Input changed')
    points = rows(folder/'daily.csv')
    bars = rows(folder/'bars.csv')
    if len(points)!=140 or len(bars)!=884:
        raise ValueError('Raw grid')
    def col(name):
        return np.array([float(r[name]) for r in points]).reshape(20,7)
    p,q = col('price'),col('prior_price')
    g = 100*np.log(p[:,1]/q[:,1])-col('log_cpi')[:,1]+col('prior_log_cpi')[:,1]
    s = np.vstack([q[:1],p])
    np.testing.assert_array_equal(s[:-1],q)
    shift = 100*np.log(s[:,2]/s[:,1])
    by_month = [[float(r['price']) for r in bars if int(r['index'])==i] for i in range(20)]
    low,high = [100*np.log([fn(x) for x in by_month]/p[:,1]) for fn in [min,max]]
    series = {}
    for market in ['close','settle']:
        b = 100*np.log(col(market)[:,1]/p[:,1])
        prior = 100*np.log(col(market)[:,0]/p[:,1])
        scale = np.std(b)*np.std(g)*len(g)
        q0 = audit['prices'][market]['panels']['1']['bounds']
        series[market] = (b,b,scale,q0['spot']['minimum'])
        series[market+'_prev'] = (np.minimum(prior,b),np.maximum(prior,b),scale,q0['staggered']['minimum'])
        if market=='close':
            series['all_bars'] = (low,high,scale,audit['five_minute']['timing']['360']['span'][0])
            lo,hi = [100*np.log(col(x)[:,1]/p[:,1]) for x in ['low','high']]
            series['extrema'] = (lo,hi,scale,q0['intraday']['minimum'])
    best = {k:math.inf for k in series}
    for start in range(0,1<<21,1<<14):
        indices = np.arange(start,start+(1<<14),dtype=np.uint32)
        u = ((indices[:,None]>>np.arange(21,dtype=np.uint32))&1)*shift
        growth = g+u[:,1:]-u[:,:-1]
        growth -= growth.mean(axis=1,keepdims=True)
        # Optimize the 20 independently adjustable futures intervals conditional on this growth.
        for key,(a,b,_,_) in series.items():
            price = np.where(growth<0,b,a)-u[:,1:]
            best[key] = min(best[key],float(np.min(np.sum(growth*price,axis=1))))
    errors = {k:abs(best[k]/d-e) for k,(_,_,d,e) in series.items()}
    if max(errors.values())>=1e-10:
        raise AssertionError(errors)
    return errors


class QuoteAlignmentTests(unittest.TestCase):
    def test_chain_against_brute_force_with_holes(self):
        rng = np.random.default_rng(107)
        n = 5
        g,b = rng.normal(size=(2,n))
        s = np.sort(rng.normal(size=(n+1,2)),axis=1)
        f = np.sort(rng.normal(size=(n,2)),axis=1)
        choices = np.array(list(itertools.product([0,1],repeat=2*n+1)))
        ds = s[np.arange(n+1),choices[:,:n+1]]
        df = f[np.arange(n),choices[:,n+1:]]
        for j in range(-1,n):
            take = np.arange(n)!=j
            x = (g+np.diff(ds,axis=1))[:,take]
            y = (b+df-ds[:,1:])[:,take]
            target = np.min(np.sum((x-x.mean(axis=1,keepdims=True))*y,axis=1))
            cost,ps,pf = qa.lower(g,b,s,f,take)
            self.assertAlmostEqual(cost,target,places=10)
            self.assertTrue(((ps==s[:,0])|(ps==s[:,1])).all())
            self.assertTrue(((pf==f[:,0])|(pf==f[:,1])).all())
        with self.assertRaises(ValueError):
            qa.lower(g,b,s[:-1],f)

    def test_same_calendar_preserves_shared_price(self):
        g = np.arange(6.)
        b = g[::-1]
        z = np.ones((7,2))
        a,d,h = qa.lower(g,b,z,z[:6])
        self.assertAlmostEqual(a,np.cov(g,b)[0,1]*5)
        np.testing.assert_array_equal(d[1:],h)
        with self.assertRaises(ValueError):
            qa.lower(g,b,z,z[:6],np.zeros(6,bool))

    def test_forecast_inputs_and_no_future_training(self):
        rng = np.random.default_rng(800)
        s,f = np.cumsum(rng.normal(size=(2,20,7)),axis=2)
        times = np.arange(20*7).reshape(20,7)
        def replay(a,t):
            rec = []
            qa.lead_replay(np.diff(a),np.diff(f),f-a,t,rec)
            return rec
        a = replay(s,times)
        self.assertEqual(len({z['label'] for z in a}),60)
        self.assertTrue(all(z['last']<z['day']<z['label'] for z in a))
        cash = s.copy()
        cash[8,2:] += 2.
        changed = replay(cash,times)
        for key in ['base','plus']:
            self.assertEqual(a[0][key],changed[0][key])
        self.assertAlmostEqual(changed[0]['target']-a[0]['target'],2.)
        times[9] = times[8]
        with self.assertRaises(ValueError):
            replay(s,times)

    def test_arrival_and_forecast_errors(self):
        rng = np.random.default_rng(707)
        b,y,ds,df = rng.normal(size=(4,20))
        history,tail = rng.normal(size=(20,11)),rng.normal(size=(20,6))
        history[:,5],tail[:,0] = ds,y
        z = b+df-ds
        update = qa.arrival(b,y,ds,df,z,history,tail,5)
        self.assertAlmostEqual(sum(update['terms']),np.corrcoef(z,y-ds)[0,1])
        qa.verify_year(qa.by_year(y,b),qa.loss(y,b))
        self.assertAlmostEqual(qa.loss(y,b)['gain'],np.mean(abs(y)-abs(y-b)))
        with self.assertRaises(ValueError):
            qa.arrival(b,y,ds,df,z,history,tail,1)

    def test_saved_records(self):
        v = qa.validate(read(qa.OUT))
        r = v['prices']['close']
        self.assertGreater(v['five_minute']['same']['leave'][0],0)
        self.assertGreater(v['five_minute']['timing']['360']['span'][0],0)
        self.assertLess(r['panels']['1']['bounds']['intraday']['minimum'],0)
        self.assertGreater(r['panels']['3']['bounds']['spot']['minimum'],0)
        self.assertLess(r['panels']['5']['bounds']['spot']['minimum'],0)
        self.assertLess(r['panels']['5']['year']['first']['gain'],0)
        r['panels']['5']['carry'] += .1
        with self.assertRaises(ValueError):
            qa.validate(v)
