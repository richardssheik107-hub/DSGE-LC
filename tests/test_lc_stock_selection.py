"""Rebuild physical flows using recorded contracts and independently re-fit each profile."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

from scripts.lc_evidence import stock_selection as st
from scripts.lc_evidence.record import read, rows, require, close


def profile(p):
    a = np.column_stack((np.ones(len(p)),p[:,:2]))
    residuals = p[:,2:]-a@np.linalg.lstsq(a,p[:,2:],rcond=None)[0]
    out = [np.corrcoef(x,y)[0,1] for i,x in enumerate(p.T) for y in p.T[i+1:]]
    return np.r_[out,np.corrcoef(residuals.T)[0,1],p.std(0,ddof=1)]


def independent(base,root,out):
    data = st.validate(read(out/'audit.json'))
    detail = rows(out/'comparisons.csv',data['local_sha256']['comparisons.csv'])
    events = rows(out/'failures.csv',data['local_sha256']['failures.csv'])
    require(len(detail)==96 and len(events)==sum(c[k]['failures'] for c in data['cases']
                                               for k in ['low','high']), 'Coverage')
    observed = st.mj.observations(base,base/'夜间推进_20261223')[0][:,:15]
    for k,block in data['observations'].items():
        values = []
        for obs in observed:
            w = obs.copy() if k=='full' else obs[1:].copy()
            if k=='lag':
                w[:,2] = obs[:-1,2]
            values.append(profile(w))
        for name,func in [('minimum',np.min),('maximum',np.max)]:
            np.testing.assert_allclose(func(values,axis=0),block[name],atol=1.e-12,rtol=0)
    for case in data['cases']:
        s = case['high']['factor']
        panel = rows(root/f'audit6A/{s}/rows.csv',case['high']['local_sha256']['rows.csv'])
        with st.fit.design(s) as key:
            m = st.fit.fj.model(st.fit.fj.CASES[key])
            for row in panel:
                for k in st.rep.FIELDS:
                    row[k] = float(row[k])
            with np.load(st.proj.paths(base,root,s,6)[0]) as bank:
                # link_error uses the solved portfolio, not the unselected deterministic one.
                m.base = bank['base']
            close(st.a.link_error(m,panel,st.rep.tape()),case['high']['max_link'],1.e-13)
        for item in [r for r in detail if int(r['factor'])==s]:
            i,t = int(item['path']),int(item['start'])
            window = panel[i::16][t:t+16]
            p,q,I,e,h,F = [np.array([v[k] for v in window]) for k in
                           ('spot','q','inv','client','earmarked','forward')]
            S = I+e+h
            inv = I+.5*(e+h)
            lags = np.diff(np.log(inv[:-1]))
            due = np.array([json.loads(v['state'])[19] for v in window])[1:]
            old = np.array([v['c'] for v in window[:-1]])
            free,pledge = [u[1:]-.99*u[:-1] for u in (I,e+h)]
            spot = q[1:]+.99*S[:-1]-S[1:]-due
            values = np.column_stack((spot,.75*old,due-.75*old,free,pledge))
            factors = np.diff(np.log(q[1:]))/np.diff(q[1:])
            for k,name in enumerate(st.PARTS):
                v = factors*np.diff(values[:,k])
                rho = np.cov(lags,v)[0,1]/np.std(lags,ddof=1)/np.std(np.diff(np.log(q[1:])),ddof=1)
                close(float(item[name]),rho,1.e-10)
            a = np.column_stack([np.diff(np.log(v)) for v in (p,q,inv)]+[np.log(F[1:]/p[1:])])
            w = a[1:].copy()
            w[:,2] = lags
            for k,vec in [('full',a),('now',a[1:]),('lag',w)]:
                actual = [float(item[k+'_'+name]) for name in st.mj.METRICS]
                np.testing.assert_allclose(actual,profile(vec),rtol=0,atol=1.e-10)
    print('Reconstructed all market calendars, transitions, 96 windows and 5 physical components.')


class StockSelection(unittest.TestCase):
    def test_files(self):
        result = st.validate(read(st.OUT))
        self.assertTrue(all(c['low']['passed_paths']<16 for c in result['cases']))
        self.assertEqual(result['cases'][0]['high']['passed_paths'],16)

    def test_contribution(self):
        q = np.array([[3.,2.,2.,1.,4.]])
        stock = np.array([[1.,2.,3.,2.,1.]])
        pieces = np.stack((q[:,1:]-2,np.full((1,4),2.)),axis=2)
        r = st.contributions(q,stock,pieces)
        close(r[0,0],np.corrcoef(np.diff(np.log(stock[0,:-1])),np.diff(np.log(q[0,1:])))[0,1])
        close(r[0,1],0.)
        pieces[0,0,0] += 1
        with self.assertRaises(AssertionError):
            st.contributions(q,stock,pieces)

    def test_lagging(self):
        y = np.random.default_rng(13).normal(size=(3,15,4))
        actual = st.profiles(y)
        v = y[1,1:].copy()
        v[:,2] = y[1,:-1,2]
        np.testing.assert_allclose(actual['lag'][1],profile(v),atol=1.e-13)
        np.testing.assert_allclose(actual['now'][1],profile(y[1,1:]),atol=1.e-13)
        self.assertFalse(np.allclose(actual['lag'][1],actual['now'][1]))

    def test_failures(self):
        tree = dict(peak=1.e-9,margin=.1,settlement=1.e-15)
        v = dict(max_link=0.,failures=0,trees=[tree])
        self.assertTrue(st.numerics(v))
        for case in [dict(max_link=2.e-8),dict(failures=1),
                     dict(trees=[dict(tree,margin=-1)]),dict(trees=[dict(tree,peak=1.e-7)])]:
            self.assertFalse(st.numerics(dict(v,**case)))


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        independent(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
