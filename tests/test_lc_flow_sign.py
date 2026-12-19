"""Closed-form, archive and optional private replay checks for 36b."""
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import flow_sign as f, flow_sign_coverage as c
from scripts.lc_evidence.record import close, digest, require, rows

lp = f.lp


class FlowSigns(unittest.TestCase):
    def setUp(self):
        self.p = lp.Panel(np.array([8.,9.,9.,7.,10.]),np.ones(5),np.ones(5),
                          np.zeros(5),np.array([1.,2.,1.,1.,1.,1.]),np.zeros(6,dtype=bool),.8)
        self.obs = lp.moment(self.p.q,[12,13,11,8,12])

    def test_mean_and_drop(self):
        self.assertEqual(self.obs.logmean[1],9.)
        self.assertAlmostEqual(self.obs.direct(self.p.q), self.obs.cov)
        omit = lp.moment(self.p.q,[12,13,11,8,12],2)
        other = c.subset(self.obs,np.array([True,True,False,True]))
        np.testing.assert_allclose(omit.slope,other.slope, atol=1.e-14)
        self.assertEqual(omit.weight[2],0.)
        self.assertAlmostEqual(omit.cov,np.cov(self.obs.p_change[[0,1,3]],
                                               self.obs.q_change[[0,1,3]])[0,1])
        with self.assertRaises(ValueError):
            lp.moment(self.p.q,[1,0,3,4,5])

    def test_stock_dates_enumerated(self):
        # Slack volumes. All 64 corners are admissible, so enumeration is exact.
        p = self.p
        obs = self.obs
        extremes = []
        for corner in product((0.,1.),repeat=6):
            i = p.survey*np.array(corner)
            term = i[1:]-p.survival*i[:-1]
            extremes.append(np.cov(obs.p_change,np.diff(term)/obs.logmean)[0,1])
        out = f.objectives(lp.Book(p,(1.,1.)), obs, 'V', [])
        self.assertAlmostEqual(out['inventory_lo'],min(extremes))
        self.assertAlmostEqual(out['inventory_hi'],max(extremes))
        self.assertAlmostEqual(out['minus_net_lo'],0.)
        self.assertAlmostEqual(out['use_hi']+out['inventory_lo'], obs.cov)

    def test_sign_and_infeasible_certificates(self):
        panel = replace(self.p,pinned=np.ones(6,dtype=bool),net=np.arange(1.,6.))
        obs = self.obs
        known = f.objectives(lp.Book(panel,(.3,.3)), obs, 'V', [])
        self.assertAlmostEqual(known['minus_net_lo'], -.3*obs.direct(panel.net))
        self.assertAlmostEqual(known['inventory_hi'],0.)
        bad = replace(panel,load=np.full(5,100.))
        trace = []
        self.assertIsNone(f.objectives(lp.Book(bad,(0,1)), obs, 'W', trace))
        self.assertGreater(trace[0]['weak'],0.)
        self.assertFalse(trace[0]['feasible'])
        self.assertEqual(len(trace),1)

    def test_preloading_dates(self):
        # Required first-month feed can be purchased before the sample only once.
        d = self.p.q.copy()
        d[:2] += 1
        p = replace(self.p,load=d,early=np.array([1.,1.,0.,0.,0.]),pinned=np.ones(6,dtype=bool))
        book = lp.Book(p,(0,1))
        v = f.objectives(book,self.obs,'Z',[])
        self.assertAlmostEqual(v['trade_min'],.5)
        no_pre = replace(p,early=np.zeros(5))
        self.assertAlmostEqual(f.objectives(lp.Book(no_pre,(0,1)),self.obs,'Z',[])['trade_min'],1.)

    def test_released_evidence(self):
        g = f.validate(f.read(f.OUT))
        x = c.validate(f.read(c.OUT))
        self.assertEqual(g['n'],1230)
        self.assertGreater(g['phase1'],0)
        self.assertEqual(x['single_reach']['high']['nonstock'],['2023-11'])
        self.assertLess(x['delivery']['open'],x['delivery']['launch'])
        self.assertGreater(x['windows']['triple']['cov'],0.)
        self.assertIn('2024-08',x['impossible_omission']['low']['nonstock'])

    def test_guard_signs_and_dates(self):
        g = f.read(f.OUT)
        r = next(v for v in g['summary']['main'] if v['feasible'])
        r['minus_net_lo'] += .01
        with self.assertRaises(ValueError):
            f.validate(g)
        z = c.read(c.OUT)
        z['summary']['delivery']['periods']['survey'][0]['earliest']='2023-07-01'
        with self.assertRaises(ValueError):
            c.validate(z)


def replay(base, folder, coverage=False):
    """Re-derive the sharp sandwich from disk without invoking HiGHS or using its bound multipliers."""
    module = c if coverage else f
    audit = f.read(module.OUT)
    summary = module.validate(audit)
    for name,h in audit['local_sha256'].items():
        require(digest(folder/name)==h, 'Private table mismatch')
    name = 'certificates.csv' if coverage else 'certificate.csv'
    archive = iter(rows(folder/name))
    n = empty = 0
    worst = 0.
    def read_bound(cost, A, b, lo, hi):
        nonlocal n, empty, worst
        r = next(archive)
        raw = {k:np.array(json.loads(r[k])) for k in ('x','cost','y','lower','upper')}
        ok = r['feasible']=='True'
        x = raw['x'][:len(cost)]
        y = raw['y']
        require(np.max(y)<=0 and np.isfinite([*x,*y]).all(), 'Dual signs')
        primal_gap = max(0., max(lo-x), max(x-hi))
        if ok:
            require(np.array_equal(raw['cost'],cost),'Cost vector')
            primal_gap = max(primal_gap,max(A@x-b))
            rhs = cost
            upper = cost@x
        else:
            empty += 1
            require(np.all(raw['cost'][:-1]==0) and raw['cost'][-1]==1 and y.sum()<0,
                    'Phase-one vector')
            rhs = np.zeros_like(cost)
            y = y/(-sum(y))
            upper = max(0.,max(A@x-b))
        # A lower bound for any point in [lo,hi], with the minimizing corner chosen
        # anew for every slope. No solver-reported box prices or status are needed.
        slope = rhs-y@A
        corner = np.where(slope>=0,lo,hi)
        bound = float(y@b + slope@corner)
        worst = max(worst,primal_gap,abs(bound-upper))
        require(worst<=lp.TOL and (ok or bound>lp.TOL), 'Uncertified result')
        close(bound,float(r['weak']),lp.TOL)
        n += 1
        return dict(feasible=ok, **raw, **{k:float(r[k]) for k in ('primal','dual','weak','error')})
    with patch.object(lp,'solve_lp',read_bound), patch.object(lp,'linprog',side_effect=AssertionError):
        if coverage:
            data = f.inputs(base)
            result, _ = c.study(data)
            result['delivery'] = c.coverage(base,data)
        else:
            result, _ = f.compute(base)
    require(next(archive,None) is None and json.loads(json.dumps(result))==summary,
            'Results reproduced exactly from saved optima')
    return dict(solved=n, infeasible=empty, max_error=worst)
