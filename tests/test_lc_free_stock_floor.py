"""Portable checks plus an optional independent, fixed-ratio calendar feasibility check."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import free_stock_floor as f
from scripts.lc_evidence.record import close, read, require, rows


def independent(z, book, regime, band):
    """Reconstruct the physical constraints directly, without either production LP builder."""
    n,k = z['Q'].shape
    a,e,h,d,toll = f.sw.A,f.sw.E,f.sw.H,f.sw.L,f.sw.T
    dim = k+4*n+1
    unit = np.eye(dim)
    cal = unit[:k]
    y,q = z['Y']@cal,z['Q']@cal
    i,p,b = unit[k:k+3*n].reshape(3,n,dim)
    orders = unit[k+3*n:]
    s = i+p
    clear = q[1:]+a*s[:-1]-s[1:]
    due = a*p[:-1]/e
    fresh = (1.-e)*due
    batch = p+np.vstack([(1.-e)*(1.-d)*orders[0],fresh])
    avail = clear-a*p[:-1]
    gap = h*avail-a*i[:-1]
    lo = i+(1.-toll)*p if book=='seller' else i
    up = {'partial':s,'seller':lo,'wide':y}[book]
    eq = np.vstack([y-s-b,a*p-e*((1.-d)*orders[1:]+d*orders[:-1])])
    mat = [z['B']@cal, lo,-up]
    rhs = [z['rhs'],z['N'][:,1],-z['N'][:,0]]
    for j,w in enumerate(f.sb.PLAN['weights']):
        mat.append(toll*w*batch)
        rhs.append(z['cap'][:,j])
    for block in (due-clear,batch-q,toll*fresh-(1.-h)*avail,b[1:]-clear):
        mat.append(block)
        rhs.append(np.zeros(len(block)))
    # With every B nonnegative, B_t <= X_t implies B_t-B_(t-1) <= X_t.
    extra = []
    if regime!='switch':
        extra.append(gap if regime=='off' else -gap)
    if band is not None:
        extra.extend([p-band[1]*q,band[0]*q-p])
    return np.vstack(mat),np.hstack(rhs),eq,np.vstack(extra) if extra else np.empty((0,dim)),i,q


def recheck(z, book, sign, band, rec, x):
    """Use an IPM phase test at the asserted lower endpoint and the archived primal at the upper."""
    m,rhs,eq,extra,i,q = independent(z,book,sign,band)
    require(len(x)==m.shape[1]+2 and x[-2]==0.,'Calendar and contract dimensions')
    v = x[:-2]
    errors = [0.,-min(v),max(abs(eq@v)),max(m@v-rhs)]
    if len(extra):
        errors.append(max(extra@v)-(0. if rec['feasible'] else rec['phase']))
    if rec['feasible']:
        close(max((i@v)/(q@v)),rec['peak'],1.e-8)
        errors.append(max((i-rec['upper']*q)@v))
        if rec['lower']==0.:
            return max(errors)
        m = np.vstack([m,extra])
        rhs = np.r_[rhs,np.zeros(len(extra))]
        extra = i-rec['lower']*q
    cost = np.r_[np.zeros(m.shape[1]),1.]
    mat = np.vstack([np.c_[m,np.zeros(len(m))], np.c_[extra,-np.ones(len(extra))]])
    sol = linprog(cost,A_ub=mat,b_ub=np.r_[rhs,np.zeros(len(extra))],
                  A_eq=np.c_[eq,np.zeros(len(eq))],b_eq=np.zeros(len(eq)),method='highs-ipm',
                  options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9,
                           'ipm_optimality_tolerance':1.e-11})
    require(sol.success and sol.fun>1.e-9,'Rejected endpoint or infeasible regime')
    if not rec['feasible']:
        errors.append(abs(sol.fun-rec['phase']))
    return max(errors)


def local(base,out):
    report = f.validate(read(f.OUT))
    require(read(out/'audit.json')==report and f.references(base)==report['references'],'Private fingerprints')
    data = rows(out/'primal.csv',report['local_sha256']['primal.csv'])
    logs = rows(out/'optimization.csv',report['local_sha256']['optimization.csv'])
    require(len(logs)==sum(1+r.get('steps',0) for r in report['cases'].values()),'Complete trace')
    cache = {}
    worst = 0.
    for key,row in zip(f.grid(),data,strict=True):
        w,s,b,k,a = key
        require(row['case']==f.name(key),'Calendar order')
        if (w,s) not in cache:
            cache[w,s] = f.sb.data(base,s,*f.PLAN['windows'][w])
        band = None if a=='free' else report['references'][a]['history'][2:]
        rec = report['cases'][row['case']]
        worst = max(worst,recheck(cache[w,s],b,k,band,rec,np.array(json.loads(row['vector']))))
    print(len(data),len(logs),worst)
    require(worst<1.e-8,'Independent matrix check')


class FreePeak(unittest.TestCase):
    def test_public_bounds_and_alternatives(self):
        report = f.validate(read(f.OUT))
        self.assertEqual(len(report['cases']),162)
        for key in f.grid():
            w,s,b,k,a = key
            r = report['cases'][f.name(key)]
            self.assertEqual(r['feasible'], b=='wide' or k!='active')
            if r['feasible']:
                if b!='wide':
                    self.assertGreater(r['lower'], max(u['ladder'][2] for u in report['references'].values()))
                    if a!='free':
                        self.assertAlmostEqual(r['peak'], r['necessary'], 7)
                elif k!='off':
                    self.assertAlmostEqual(r['peak'],0.,7)
                baseline = report['cases'][f.name(('all',0,b,k,a))]
                self.assertAlmostEqual(baseline['peak'],r['peak'],7)
        for item,value in [('peak',0.),('lower',1.),('feasible',False)]:
            bad = deepcopy(report)
            bad['cases']['all/0/partial/switch/free'][item] = value
            with self.assertRaises(ValueError):
                f.validate(bad)

    def test_variable_denominator_and_regime_infeasibility(self):
        # Two months with exact Y=.6 and Q allowed to vary between .8 and 1.2.
        # At E=0 the seller book fixes I=.4. Its smallest possible peak is 1/3.
        ids = np.eye(4)
        z = dict(Y=ids[:2],Q=ids[2:],B=np.vstack([ids,-ids]),
                 rhs=np.array([.6,.6,1.2,1.2,-.6,-.6,-.8,-.8]),
                 q=np.tile([.8,1.2],(2,1)),N=np.full((2,2),.4),cap=np.ones((2,3)))
        for sign in ('switch','off','active'):
            r,_,x = f.solve(z,'seller',sign,[0.,0.])
            self.assertEqual(r['feasible'],sign!='active')
            if r['feasible']:
                self.assertLessEqual(r['lower'],1./3.)
                self.assertGreaterEqual(r['upper'],1./3.)
            self.assertLess(recheck(z,'seller',sign,[0.,0.],r,x),1.e-8)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--local',type=Path,nargs=2,required=True)
    local(*cli.parse_args().local)
