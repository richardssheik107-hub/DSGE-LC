"""Independent physical-direction, observation and subset checks for the 347 follow-up."""
from collections import defaultdict
from copy import deepcopy
from datetime import date
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import emp_daily_support as u
from scripts.lc_evidence.record import read, require, rows, digest
from tests import test_lc_emp_daily as day, test_lc_emp_visibility as before
from tests import test_lc_emp216_dynamic as check


def cases():
    # An alternative enumeration by actual rank, field and month.
    labels = [(rank, f, i) for rank in range(1,11) for f in ('close','settle')
              for i in range(-1,26)]
    for j in range(26):
        yield 'single_omission', j, np.array([t[2]==j for t in labels])
    for j in range(26):
        yield 'exclude_omission', j, np.array([t[2]!=j for t in labels])
    for j in range(20):
        key = j//2+1, ('close','settle')[j%2]
        yield 'one_clock', j, np.array([t[:2]==key for t in labels])
    for j in range(10):
        yield 'one_rank', j, np.array([t[0]==j+1 for t in labels])


def panels(join, sd):
    raw = rows(join/'clocks.csv',read(u.m.d.s.layer.OUT)['local_sha256']['clocks.csv'])
    base, wind, polys = [], [], []
    for rank in range(1,11):
        r = [x for x in raw if int(x['rank'])==rank]
        h = [date.fromisoformat(x['month']+'-01') for x in r]+[date(2026,7,1)]
        days = np.array([(b-a).days for a,b in zip(h[:-1],h[1:],strict=True)])
        p, w = np.log([[float(a[c]) for a in r] for c in ['spot','p216_lc_battery_wind']])
        for quote in ('close','settle'):
            a,b,c = [day.actual(r, quote, x, days) for x in (p,w,(p+w)/2.)]
            for omit in range(-1,26):
                selected = np.array([j for j in range(25) if j!=omit and j+1!=omit])
                base.append(check.raw(a/sd,selected))
                wind.append(check.raw(b/sd,selected))
                polys.append(check.polynomials(c,(w-p)/2.,selected,sd))
    ix = [check.PAIRS.index((j,j)) for j in range(6)]
    def normalize(a):
        y = np.array(a)
        return y/y[:,ix].mean(1,keepdims=True)
    return normalize(base),normalize(wind),np.stack(polys)


def bound(record,G,raw,alt):
    diag = [check.PAIRS.index((j,j)) for j in range(6)]
    w = np.array(record['weight'])
    D = G[:,diag].mean(1)
    a = min(record['spectral'],record['report'])
    Q = np.einsum('k,nkab->nab',w,G)-a*D
    worst = np.array([check.cap(q) for q in Q])
    denominator = np.array([check.cap(d) if x<=0 else -check.cap(-d)
                            for x,d in zip(worst,D,strict=True)])
    interval = -worst/denominator
    require(denominator.min()>0. and
            (np.minimum(a-raw@w,a-alt@w)>=interval-1.e-10).all(),'Certified joint spot interval')
    return np.column_stack([a-raw@w,a-alt@w,interval])


def masses(profile, keep):
    permitted = profile[keep].min(axis=0)
    other = profile[~keep].min(axis=0)
    mass = np.zeros(3)
    positive = permitted>1.e-5
    mass[positive] = (permitted[positive]-1.e-5)/(permitted[positive]-other[positive])
    return mass


def local(folder, join, root):
    cert = u.validate(read(u.OUT))
    require(read(root/'audit.json')==cert and digest(root/'witness.json')==cert['witness'],
            'Corresponding files')
    previous = rows(root/'parent_weights.csv',cert['local_sha256']['parent_weights.csv'])
    require(abs(sum(float(r['mass']) for r in previous)-1.)<1.e-9, 'Full witness weights')
    policy_records = read(root/'witness.json')
    sd = np.asarray(read(u.e.OUT)['scales']['extended'])
    y, y2, G = panels(join, sd)
    reports = cert['reports']
    accounting = read(u.m.OUT)['reports']
    full, = [r for r in accounting if u.m.code(r)==('extended','fixed','dynamic','clocks',None)]
    profile = bound(full,G,y,y2)
    mass = masses(profile,np.arange(len(y))%27==0)
    require(abs(mass[0]-cert['deletion_mass'])<1.e-9 and
            abs(mass[2]-cert['robust_deletion_mass'])<1.e-9 and
            1.-float(previous[0]['mass'])>=mass[0]-1.e-9, 'Entire deletion weight')
    errors = u.e.recording(26,sd)
    errors /= errors[:,before.DIAGONAL].mean(1,keepdims=True)
    weights, rays, primal = [],defaultdict(list),{}
    biggest = 0.
    cache = {}
    for i, (r,w,(kind,j,retain)) in enumerate(zip(reports,policy_records,cases(),strict=True)):
        require(r['kind']==kind==w['kind'] and r['group']==j==w['group'] and
                r['n']==int(retain.sum()), 'Exact group membership')
        a = np.array(r['weight'])
        weights.append(a)
        biggest = max(biggest,abs((errors@a).min()-r['report']),
                      abs((y[retain]@a).max()-r['empirical']))
        if r['result']=='separated':
            key = tuple(a)
            if key not in cache:
                cache[key] = bound(r,G,y,y2)
            profile = cache[key]
            low = profile[retain].min(axis=0)
            biggest = max(biggest,abs(low-np.array([r[k] for k in
                          ('original','wind','interval')])).max())
            if kind=='exclude_omission':
                mass = masses(profile,retain)
                biggest = max(biggest, abs(mass[0]-r['min_mass']),abs(mass[2]-r['robust_mass']))
                require(float(previous[j+1]['mass'])>=mass[0]-1.e-9, 'Necessary omitted month')
        if r['upper'] is not None:
            ids, coeff = zip(*w['market'],strict=True)
            require(retain[list(ids)].all() and min(coeff)>=0. and abs(sum(coeff)-1.)<1.e-9 and
                    abs(sum(z['mass'] for z in w['model'])-1.)<1.e-9,'Same admissible combination')
            primal[i] = -(np.array(coeff)@y[list(ids)])
            for z in w['model']:
                require(z['mass']>=0.,'Positive model mass')
                if 'report' in z:
                    primal[i] += z['mass']*errors[z['report']]
                else:
                    k,s,t,a = z['group']
                    require(a in (0.,1.),'Early or late direction')
                    rays[k,s,t].append((i,z['mass'],a,np.array(z['direction'])))
    print('Group definitions, original, alternate and interval checks',biggest,flush=True)
    low = np.full(len(weights),np.inf)
    for i in range(37):
        h = before.signals(u.e.S.sp.load(folder,i)[1],26)
        for j in range(3):
            for t in before.AGES:
                x = before.levels(h,26,t,j,sd)
                for k, coefficient, a, direction in rays.pop((i,j,t),[]):
                    p = before.point(x,a,direction)
                    primal[k] += coefficient*p/p[before.DIAGONAL].mean()
                for a in (0.,1.):
                    mats, _ = before.operators(x,6,a)
                    value = np.linalg.eigvalsh(np.einsum('sa,akl->skl',weights,mats))[:,0]
                    low = np.minimum(low,value)
    require(not rays, 'All physical witnesses')
    biggest = max(biggest,abs(low-np.array([r['spectral'] for r in reports])).max(),
                  max(abs(reports[i]['upper']-np.abs(q).max()) for i,q in primal.items()))
    require(biggest<1.e-7,'Support checks')
    print('Verified 82 subsets, maximum deviation',biggest)


class Subsets(unittest.TestCase):
    def test_coverage(self):
        u.validate(read(u.OUT))
        for (a,b,mask),(c,d,idx) in zip(cases(),u.selections(),strict=True):
            self.assertEqual((a,b),(c,d))
            np.testing.assert_array_equal(np.flatnonzero(mask),idx)

    def test_mass(self):
        bound = u.minimum_weight(.2,-.1)
        self.assertAlmostEqual((1-bound)*.2+bound*(-.1),1.e-5)
        self.assertEqual(u.minimum_weight(0.,0.),0.)
        with self.assertRaises(ValueError):
            u.minimum_weight(.2,.01)

    def test_dropped_subset(self):
        c = deepcopy(read(u.OUT))
        c['reports'].pop()
        with self.assertRaises(ValueError):
            u.validate(c)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
