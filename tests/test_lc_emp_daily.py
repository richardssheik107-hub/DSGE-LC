"""Rebuild every #347 empirical vector and both sides of all spectral brackets."""
from collections import defaultdict
from copy import deepcopy
from datetime import date
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import emp_daily as m
from scripts.lc_evidence.record import read, require, rows, digest
from tests import test_lc_emp_visibility as before
from tests import test_lc_emp216_dynamic as check


def actual(r, col, x, days):
    out = check.panel(x, r, col)
    q = np.array([sum(float(t[k]) for k in ('sc','mica','salt')) for t in r])
    out[:,1] = np.diff(np.log(q/days))
    return out


def verify_contrast(lines, label, path, G, observed, panel, quotes, daily, recorded):
    """Check every eligible frozen contrast using independently computed daily prices."""
    lo, hi, raw = [], [], []
    diag = [check.PAIRS.index((k,k)) for k in range(6)]
    for i, r in lines:
        target = r['target']
        if target=='primary' and label!=(10, 'close', -1):
            continue
        if target=='clocks' and label[2]!=-1:
            continue
        record = recorded.pop((*path, i, *label))
        count, ix, mask = before.columns(r)
        weight = np.asarray(r['weight'])*mask
        D = G[diag[:count]].mean(0)
        floor = min(r['spectral'],r['report'])
        Q = np.tensordot(weight, G[ix], axes=1)-floor*D
        threshold = check.cap(Q)
        lower = -threshold/(check.cap(D) if threshold<0 else -check.cap(-D))
        orig, wind = quotes
        test = np.where(Q[0,1:]>=0.,wind,orig)
        _, col, omit = label
        sel = np.array([j for j in range(len(test)-1) if j!=omit and j+1!=omit])
        obs = check.raw(actual(panel, col, test, daily[0])/daily[1], sel)
        expected = floor-observed[:, ix]@weight/observed[:,diag[:count]].mean(1)
        choice = floor-obs[ix]@weight/obs[diag[:count]].mean()
        require(min(choice,expected.min())>=lower-1.e-9, 'Direct interval test')
        lo.append(abs(lower-float(record['interval'])))
        hi.append(abs(choice-float(record['switch'])))
        raw.extend([abs(expected[0]-float(record['original'])),abs(expected[1]-float(record['wind']))])
    return max(lo+hi+raw, default=0.)


def independent_data(cert, table, key, n, scale, recorded):
    frozen, sd = m.d.frozen()
    base = np.array(sd[key])
    old = [(i,r) for i,r in frozen.items() if r['period']==key]
    new = [(i,r) for i,r in enumerate(cert['reports']) if r['period']==key and
           r['scale']==scale and r['result']=='separated']
    hist = []
    p10 = [r for r in table if int(r['rank'])==10][:n]
    t = [date.fromisoformat(r['month']+'-01') for r in p10]
    t.append(date(2026, 3 if n==22 else 7, 1))
    days = np.array([(b-a).days for a,b in zip(t[:-1],t[1:],strict=True)])
    quote = np.log([float(r['spot']) for r in p10])
    day10 = actual(p10,'close',quote,days)
    if scale=='daily':
        base[1] = day10[:,1].std(ddof=1)
    np.testing.assert_allclose(base, cert['scales'][key][scale], atol=1.e-13, rtol=0.)
    rng = np.random.default_rng(202612251549)
    worst = 0.
    for rank in range(1,15 if n==22 else 11):
        r = [u for u in table if int(u['rank'])==rank][:n]
        p, w = np.log([[float(u[k]) for u in r] for k in ('spot','p216_lc_battery_wind')])
        for col in ('close','settle'):
            center = actual(r,col,(p+w)/2.,days)
            variants = [actual(r,col,x,days) for x in (p,w,p+rng.random(n)*(w-p))]
            for omit in range(-1,n):
                sel = np.array([j for j in range(n-1) if omit not in (j,j+1)])
                full = np.stack([check.raw(z/base,sel) for z in variants])
                hist.append(full[0])
                G = check.polynomials(center, (w-p)/2., sel, base)
                for category, items in [('original_weights', old if scale=='fixed' else []),
                                        ('daily_search',new)]:
                    err = verify_contrast(items, (rank,col,omit), (key,category), G, full,
                                          r,(p,w),(days,base),recorded)
                    worst = max(worst, err)
    require(worst<1.e-9, 'Matched and interval directions')
    print('Daily vectors and original / Wind / interior / switch',key,scale,worst,flush=True)
    return dict(sd=base, M=m.e.recording(n,base), primary=check.raw(day10/base,np.arange(n-1))[None],
                clocks=np.stack(hist[::n+1]),wide=np.stack(hist))


def prepare(cases, data):
    rays = defaultdict(list)
    groups = defaultdict(list)
    model, truth = [], []
    for j, (r,w) in enumerate(cases):
        require(m.code(r)==m.code(w) and w['share']==r['share']=='free', 'Same visibility group')
        k, use, mask = before.columns(r)
        terms, ts = before.normalized(r, data[r['target']])
        errors, es = before.normalized(r, data['M'])
        price = np.asarray(r['weight'])
        require(abs(np.max(terms@price)-r['empirical'])<1.e-9 and
                abs(np.min(errors@price)-r['report'])<1.e-9, 'Empirical and recording supports')
        z = np.zeros(10 if k==4 else 25)
        z[:len(use)] = price*mask
        groups[k].append((j,z))
        a = np.array(w['market'])
        b = np.array([p['mass'] for p in w['model']])
        require(min(a[:,1].min(),b.min())>=0. and
                max(abs(a[:,1].sum()-1.),abs(b.sum()-1.))<1.e-10 and
                np.array_equal(np.arange(len(terms)), ts), 'Valid convex mixture')
        truth.append(a[:,1]@terms[a[:,0].astype(int)])
        model.append(np.zeros(len(price)))
        for t in w['model']:
            if 'report' in t:
                pos, = np.flatnonzero(es==t['report'])
                model[j] += t['mass']*errors[pos]
            else:
                i,stock,start,a = t['group']
                require(a in [0.,1.] and abs(np.linalg.norm(t['direction'])-1.)<1.e-9, 'Raw ray')
                rays[i,stock,start].append((j,t['mass'],a,np.array(t['direction'])))
    return rays, {k:(np.array([j for j,a in vv]), np.stack([a for j,a in vv]))
                  for k,vv in groups.items()}, model, truth


def replay(cases, data, policies, n):
    rays, groups, model, truth = prepare(cases, data)
    bounds = np.full(len(cases), np.inf)
    for i, z in enumerate(policies):
        H = before.signals(z, n)
        for stock in range(3):
            for t in before.AGES:
                x = before.levels(H,n,t,stock,data['sd'])
                for j, mass, a, direction in rays.pop((i,stock,t),[]):
                    U, _ = before.normalized(cases[j][0], before.point(x,a,direction)[None])
                    model[j] += mass*U[0]
                for k, (ids, w) in groups.items():
                    for timing in (0.,1.):
                        A, _ = before.operators(x,k,timing)
                        eig = np.linalg.eigvalsh(np.einsum('sa,akl->skl',w,A))[:,0]
                        bounds[ids] = np.minimum(bounds[ids], eig)
    require(not rays and len(cases)==23, 'All daily directions')
    worst = 0.
    for i, (r,w) in enumerate(cases):
        high = float(abs(model[i]-truth[i]).max())
        worst = max(worst, abs(r['upper']-high), abs(bounds[i]-r['spectral']))
    require(worst<1.e-7, 'Independent primal support and dual eigenvalues')
    print('Verified 23 brackets',cases[0][0]['period'],cases[0][0]['scale'],worst,flush=True)


def local(folder, join, root):
    z = m.validate(read(m.OUT))
    require(z==read(root/'audit.json') and digest(root/'witness.json')==z['witness'] and
            all(digest(root/name)==h for name,h in z['local_sha256'].items()), 'Local records')
    table = rows(join/'clocks.csv',read(m.d.s.layer.OUT)['local_sha256']['clocks.csv'])
    stored = rows(root/'sources.csv')
    recorded = {(r['period'], r['stage'], int(r['index']), int(r['rank']), r['quote'],int(r['omit'])):r
                for r in stored}
    require(len(recorded)==len(stored)==z['rows'], 'Unique rows')
    records = list(zip(z['reports'],read(root/'witness.json'),strict=True))
    models = [m.e.S.sp.load(folder,i)[1] for i in range(37)]
    for key,n in [('prior',22),('extended',26)]:
        for scale in ['fixed','daily']:
            data = independent_data(z,table,key,n,scale,recorded)
            cases = [(r,w) for r,w in records if r['period']==key and r['scale']==scale]
            replay(cases,data,models,n)
    require(not recorded, 'All quoted directions')


class Daily(unittest.TestCase):
    def test_record(self):
        z = m.validate(read(m.OUT))
        self.assertEqual(len(z['existing']),58)
        self.assertEqual(len(z['reports']),92)

    def test_reject_changes(self):
        z = deepcopy(read(m.OUT))
        z['scales']['extended']['daily'][0] *= 1.2
        with self.assertRaises(ValueError):
            m.validate(z)
        z = deepcopy(read(m.OUT))
        z['reports'].pop()
        with self.assertRaises(ValueError):
            m.validate(z)

    def test_day_count(self):
        # A fixed daily rate yields different monthly totals in February and March.
        r = [dict(sc=x, mica=x, salt=x, cpi=1., mysteel=1., close=1.)
             for x in (31.,28.,31.)]
        y = actual(r,'close',np.zeros(3),np.array([31.,28.,31.]))
        np.testing.assert_allclose(y[:,1],0.,atol=1.e-15)
        np.testing.assert_allclose(y[:,4:],0.,atol=1.e-15)
        self.assertLess(np.diff(np.log([31.,28.,31.])).prod(), 0.)

    def test_reweight_every_covariance(self):
        x = np.random.default_rng(618).normal(size=(23,6))
        raw = check.raw(x,np.arange(23))
        f = np.ones(6)
        f[1] = .25
        k = m.multipliers(np.ones(6),f)
        np.testing.assert_allclose(raw*k, check.raw(x/f, np.arange(23)))
        self.assertEqual(k[-1],16.)
        self.assertEqual(k[-4],4.)
        self.assertEqual(k[0],1.)

    def test_dates_and_masks(self):
        self.assertEqual(len(set(m.schemes())),92)
        cases = [m.subset(dict(target=s,block=b,mask=a) if a is not None else
                          dict(target=s,block=b)) for b,s,a in m.scope()]
        self.assertEqual(sorted(v for v in cases if v is not None), list(range(16)))


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
