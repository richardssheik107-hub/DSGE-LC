"""Independent least-squares checks of the frozen G6 hypothesis and accounting."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import basis_parts as bp
from scripts.lc_evidence.record import read, require, rows


def direct(x, expected, risk, following=None):
    p, q, i, basis = x.T
    a = np.column_stack([np.ones_like(p), p, q])

    def remove(y):
        return y-a@np.linalg.lstsq(a, y, rcond=None)[0]

    stock, b, e, d = map(remove, (i, basis, expected, risk))
    norm = np.linalg.norm
    den = norm(stock)*norm(b)
    result = dict(basis=stock@b/den, forecast=stock@e/den, premium=stock@d/den,
                  risk_bound=norm(d)/norm(b), direction=norm(e/norm(e)-b/norm(b)),
                  rho_forecast=np.corrcoef(stock, e)[0, 1])
    if following is not None:
        y = remove(following)
        result.update(rho_realized=np.corrcoef(stock, y)[0, 1],
                      realized=stock@y/den, quote_minus_realized=stock@(b-y)/den)
    return result


class TestParts(unittest.TestCase):
    def test_covariance_and_price_equality(self):
        rng = np.random.default_rng(20261223208)
        p, q, i, g, d = rng.normal(0., .02, (5, 3, 15))
        g[:, 0] = 0.
        P = np.ones_like(p)
        F, E = np.exp(g-d), np.exp(g)
        parts = {k:np.zeros_like(p) for k in bp.COLUMNS}
        parts['adjust_now'] = E-P
        split = bp.price_split(P, F, E, parts, E)
        tape = np.stack([p, q, i, g-d], axis=2)
        result = bp.decompose(tape, split)
        for j in range(len(p)):
            for k,v in direct(tape[j], g[j], d[j]).items():
                self.assertAlmostEqual(result[k][j], v, places=12)
        np.testing.assert_allclose(result['forecast'], result['adjust'], atol=1.e-12)
        tape[:, :, 1] = p
        with self.assertRaises(ValueError):
            bp.decompose(tape, split)

    def test_discounted_price_is_not_expectation(self):
        p = SimpleNamespace(gamma=[1.,1.,1.,1.], beta=.98, inventory_survival=.9,
                            storage_linear=0., storage_quadratic=0.)
        model = SimpleNamespace(p=p, prob=np.array([.25,.75]), share=.2)
        z = dict(spot=np.array([1.]), forward=np.array([1.3]), inv=np.ones(1), consumption=np.ones((1,4)))
        child = dict(spot=np.array([1.,2.]), consumption=np.array([[1.]*4,[2.]*4]))
        zero = lambda n: dict(U=np.zeros(n), adjust_i=np.zeros(n))
        # Current inventory Euler residual 1 - .9*.98*(.25*1+.75*2/2).
        result = bp.price_terms(model,z,child,zero(1),zero(2),np.array([1.-.9*.98]))
        self.assertAlmostEqual(result['forecast'][0], 1.75)
        self.assertAlmostEqual(result['premium'][0], .45)
        self.assertAlmostEqual(result['price_I'][0], 1.6)

    def test_negative_bound(self):
        rng = np.random.default_rng(78208)
        free = np.exp(.03*rng.normal(size=(6,16)))
        extra = np.exp(.03*rng.normal(size=(6,16)))
        x = rng.normal(size=(6,15,4))
        x[:, :, 3] = -.5*np.diff(np.log(free))+.02*rng.normal(size=(6,15))
        g, e = bp.joint.surface(dict(inv=free, physical=free+extra),16)
        low, high = bp.signed_floor(x,g,e)
        self.assertLess(min(high),0.)
        for fraction, fixed in [(.07,.19),(.372,2.36),(.988,218.)]:
            x[:, :, 2] = np.diff(np.log(free+fraction*extra+fixed))
            for a, floor in zip(x,low,strict=True):
                d = np.column_stack([np.ones(len(a)),a[:, :2]])
                residual = a[:, 2:]-d@np.linalg.lstsq(d,a[:, 2:],rcond=None)[0]
                self.assertGreaterEqual(np.corrcoef(residual.T)[0,1]+1.e-12,floor)

    def test_evidence(self):
        v = bp.validate(read(bp.OUT))
        self.assertEqual(v['stride'], 2)
        for role in bp.mc.ROLES:
            u = v['cases'][role]['windows']['matched']
            self.assertGreater(u['margin'], 0.)
            self.assertGreater(u['required'], u['risk_scale'])
        for field in ('premium', 'adjust_next', 'd_var'):
            bad = deepcopy(v)
            bad['cases']['reference']['windows']['matched']['views']['free'][field][1] += .1
            with self.assertRaises(ValueError):
                bp.validate(bad)


def realized_check(base, folder, record):
    saved = rows(folder/'observed.csv', record['local_sha256']['observed.csv'])
    _, _, calendar, _ = bp.joint.observations(base,base/'夜间推进_20261223')
    index = {(r['slot'], r['month']):r for r in calendar}
    require(len(saved)==len({(x['window'],x['view']) for x in saved})==96, '48 quote conventions')
    for r in saved:
        survey, mode, slot = r['view'].split('/')
        n = bp.PLAN['windows'][r['window']][1]
        book = [index[slot,m] for m in bp.joint.DATES[:n+1]]
        p, q, i, f = map(np.array, zip(*[(x['spot']/x['cpi'], x['q'], x[survey.lower()],
                                          x[mode]/x['spot']) for x in book], strict=True))
        last = [index['10',m] for m in bp.joint.DATES[2:n+2]]
        future = np.array([x['spot']/x['cpi'] for x in last])
        x = np.column_stack([np.diff(np.log(p)), np.diff(np.log(q)), np.diff(np.log(i)),
                             np.log(f[1:]), np.log(future/p[1:])])
        a = np.column_stack([np.ones(n), x[:, :2]])
        residual = x[:, 2:]-a@np.linalg.lstsq(a,x[:, 2:],rcond=None)[0]
        np.testing.assert_allclose(np.corrcoef(residual.T)[0,1:],
                                   [float(r['basis']),float(r['rho_next'])],atol=1.e-10,rtol=0.)


def local(base, replay, folder):
    v = bp.validate(read(bp.OUT))
    realized_check(base,folder,v)
    saved = rows(folder/'profiles.csv',v['local_sha256']['profiles.csv'])
    series = bp.joint.histories(base/'夜间推进_20261223')
    seen = set()
    for role, panel in series.items():
        m = v['cases'][role]
        for name, group in m['realized_all'].items():
            end = bp.PLAN['windows'][name][1]
            grid, err = bp.joint.surface(panel,16)
            x = bp.joint.model(panel,0.)
            x[:, :end, 3] = x[:, 1:end+1, 0]
            low,_ = bp.signed_floor(x[:, :end],grid[:, :end],err[:, :end])
            np.testing.assert_allclose(np.min(low),group['floor'],atol=1.e-12,rtol=0.)
            for j in range(256):
                p, q = np.diff(np.log([panel['spot'][j],panel['q'][j]]))
                s = panel['inv'][j]+.378*(panel['physical'][j]-panel['inv'][j])+.024
                a = np.column_stack([np.ones(end),p[:end],q[:end]])
                b = np.column_stack([p[1:end+1],np.diff(np.log(s))[:end]])
                r = b-a@np.linalg.lstsq(a,b,rcond=None)[0]
                require(np.corrcoef(r.T)[0,1]>=low[j]-1.e-11,'Off-grid lower bound')
        detail = rows(replay/role/'terms.csv',m['terms_sha256'])
        ep = np.full((256,16),np.nan)
        for row in detail:
            ep[int(row['path']), int(row['t'])-53] = float(row['forecast'])
        require(np.isfinite(ep[::2]).all() and np.isnan(ep[1::2]).all(), 'Preselected paths')
        for r in saved:
            if r['role']!=role:
                continue
            j, name, share = int(r['path']), r['window'], r['view']
            n = bp.PLAN['windows'][name][1]
            lam = bp.PLAN['shares'][share]
            levels = (1.-lam)*panel['inv'][j]+lam*panel['physical'][j]
            p, f, q, i = np.log([panel['spot'][j], panel['forward'][j], panel['q'][j], levels])
            x = np.column_stack([np.diff(p), np.diff(q), np.diff(i), (f-p)[1:]])
            e = np.log(ep[j])
            check = direct(x[:n], (e-p[1:])[:n], (e-f[1:])[:n],
                           np.diff(p)[1:n+1] if n<16 else None)
            for k, value in check.items():
                np.testing.assert_allclose(float(r[k]),value,rtol=0.,atol=1.e-10)
            seen.add((role,name,share,j))
    require(len(seen)==len(saved)==2*3*3*128,'All paths and windows')


if __name__=='__main__':
    if len(sys.argv)==5 and sys.argv[1]=='--local':
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
