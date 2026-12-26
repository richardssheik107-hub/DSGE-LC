"""Independent retained-share recovery, calendar, and corrected dual checks for #478."""
import argparse
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import unittest
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning

from scripts.lc_evidence import delivery_calendar as m
from scripts.lc_evidence.record import VERIFY,read,rows,require,months

FLOW = months('2024-07','2026-06')
OBS = [t for t in FLOW[1:] if t!='2025-04']
SC = ['sc','mica','salt','recycle']


def inputs(study,v):
    def source(key,folder,file,area='实据校核_20261225'):
        r = read(VERIFY/f'lc_evidence_{key}_20261225.json')
        return rows(study/area/(folder+v)/file,r['local_sha256'][file])
    survey = source('live_coverage_level','库存月数','levels.csv')
    limits = source('live_coverage_level','库存月数','support.csv')
    lookup = {r['month']:r for r in survey if r['survey']=='steel'}
    values = {r['month']:r for r in source('emp_routes','工艺','routes.csv','真实校准_20261225')}
    plans = {r['target']:r for r in source('live_plan','排产','issues.csv')}
    require(sorted(lookup)==OBS and set(FLOW)<=values.keys() and set(FLOW)<=plans.keys(),'Same chronology')
    results = {}
    for origin,group,scope in product(['steel','direct'],['all','dynamic'],['matched','band']):
        cap = max(float(x['upper']) for x in limits if group=='all' or x['dynamic']=='1')
        low,high,volume = [],[],[]
        birth = {}
        for t in FLOW:
            line = [float(values[t][k+'_t']) for k in SC]
            total = sum(line)
            q = float(plans[t]['reported'])
            half = float(plans[t]['actual_half'])
            if origin=='direct':
                d = .5 if scope=='band' else 0.
                birth[t] = [[k-d,k+d] for k in line]
            elif scope=='matched':
                birth[t] = [[q*k/total]*2 for k in line]
            else:
                birth[t] = [[(q-half)*(k-.5)/(total+1.),(q+half)*(k+.5)/(total-1.)] for k in line]
            if t in lookup:
                obs = lookup[t]
                require(float(obs['output'])==q and float(obs['half'])==half and
                        abs(float(obs['original'])-sum(line[:3]))<1.e-8,'Matched production')
                x,y = float(obs['inventory']),float(obs['other'])
                low.append(x if scope=='matched' else min(x,y))
                high.append(x if scope=='matched' else max(x,y))
                volume.append(q if scope=='matched' else max(q+half,sum(line[:3])+1.5))
        results[origin,group,scope] = np.array(low),np.array(high),np.array(volume),birth,cap
    return results


def record_matrix(birth,start,route,direction):
    """Direct monthly percentages; calendar gaps cannot truncate a previous cohort."""
    ids = [k for k in SC if route in (k,'all')]
    n = 4+len(ids)
    # Rows carry coefficients of s(0) and s(1), not duration shares.
    A = np.zeros((2,len(OBS),n,2))
    for i,t in enumerate(OBS):
        for age,u in enumerate([t,FLOW[FLOW.index(t)-1]]):
            for j,k in enumerate(SC):
                pos = 4+ids.index(k) if k in ids and u>=start else j
                A[:,i,pos,age] = birth[u][j]
    signs = []
    if direction in ('down','up'):
        for j,k in enumerate(ids):
            for age in [0,1]:
                r = np.zeros((n,2))
                r[j+4,age],r[SC.index(k),age] = 1.,-1.
                signs.append(r if direction=='down' else -r)
    return A,np.array(signs).reshape(-1,n,2)


def verify_row(data,A,limits,item):
    lo,hi,q,_,cap = data
    which = np.array([t!=item['omitted'] for t in OBS])
    lo,hi,q = lo[which],hi[which],q[which]
    n,r = len(lo),A.shape[2]
    rates = np.array(json.loads(item['duration'])).reshape(r,2)
    prices = np.array(json.loads(item['prices']))
    require(prices.shape==(2*n+r+len(limits),) and min(prices)>=0. and
            np.isfinite(prices).all() and rates.min()>=0.,'Signed weights')
    retained = np.column_stack((rates.sum(1),rates[:,1]))
    require(retained.max()<=1.+1.e-8 and (retained[:,1]<=retained[:,0]).all()
            and np.max(np.sum(limits*retained,axis=(1,2)),initial=0.)<=1.e-8,'Age and direction constraints')
    small,large = (A[:,:,:,0]@retained[:,0]+A[:,:,:,1]@retained[:,1])[:,which]
    raw = lo-large-cap*q
    upper = max(0.,float(np.max(raw/q)))
    require(abs(upper-float(item['upper']))<1.e-9 and (small-hi).max()<=1.e-5 and
            (raw-upper*q).max()<=1.e-5,'Physical replay')
    # Apply the stored prices to the original retention basis. A unit share
    # lasting two months loads on both ages, so both dual coefficients apply.
    plus,minus = np.zeros(len(OBS)),np.zeros(len(OBS))
    plus[which] = prices[:n]
    minus[which] = prices[n:2*n]
    shadow = np.einsum('i,ija->ja',plus,A[0])-np.einsum('i,ija->ja',minus,A[1])
    total = prices[2*n:2*n+r]
    shadow[:,0] += total
    shadow += np.einsum('d,dja->ja',prices[2*n+r:],limits)
    # Bound each probability by one, and bound slack by the all-zero policy.
    charge = np.maximum(0.,-shadow[:,0]).sum()+np.maximum(0.,-shadow.sum(1)).sum()
    charge += max(0.,minus[which]@q-1.)*max(0.,float((lo/q-cap).max()))
    lower = max(0.,float(minus[which]@(lo-cap*q)-plus[which]@hi-total.sum()-charge)-1.e-10)
    require(abs(lower-float(item['lower']))<1.e-9 and -1.e-9<=upper-lower<1.e-7,'Finite dual proof')
    outcome = 'excluded' if lower>1.e-7 else ('possible' if raw.max()<=1.e-5 else 'open')
    require(outcome==item['status'],'No difference in the economic verdict')
    return outcome


def audit(study,v,dest):
    official = m.validate(read(dest/'audit.json'))
    require(official==read(m.OUT),'Same public aggregate')
    table = rows(dest/'bounds.csv',official['local_sha256']['bounds.csv'])
    data = inputs(study,v)
    checked,seen = 0,set()
    lookup = {}
    for row in table:
        design = row['source'],row['group'],row['scope']
        spec = design,row['start'],row['route'],row['direction']
        if spec not in lookup:
            lookup[spec] = record_matrix(data[design][3],*spec[1:])
        key = spec,row['omitted']
        require(key not in seen and design in data and row['omitted'] in ['',*OBS],'Unique deletion')
        seen.add(key)
        verify_row(data[design],*lookup[spec],row)
        checked += 1
    require(checked==44344 and len(lookup)==1928,'Complete independent coverage')
    reconstructed = m.aggregate(table)
    require(all(official[k]==r for k,r in reconstructed.items()),'Aggregate directions')
    # Recount the main and leave-one tables without using array reshaping.
    for start,item in official['starts'].items():
        for d,report in item['tests'].items():
            for k in SC:
                possible = sum(1 for design in data if ((design,start,k,d),'') in seen)
                require(possible==8,'No missing design')
            labels = [r for r in table if r['start']==start and r['direction']==d and r['route'] in SC]
            require(report['routes']==[sum(r['route']==k and not r['omitted'] and
                    r['status']=='possible' for r in labels) for k in SC] and report['omitted']==
                    [sum(bool(r['omitted']) and r['status']==s for r in labels)
                     for s in ('possible','excluded','open')],'Independent date and direction counts')
    print('Direct stock and dual verification',v,checked,flush=True)



class CalendarTests(unittest.TestCase):
    def test_calendar(self):
        self.assertEqual(len(m.STARTS),16)
        self.assertEqual((m.STARTS[0],m.STARTS[-1]),('2024-12','2026-03'))
        self.assertEqual(m.DATES,OBS)
        self.assertEqual(sum(t<'2025-04' for t in OBS),8)
        self.assertEqual(sum(t<'2025-05' for t in OBS),8)
        self.assertEqual(sum(t<'2025-10' for t in OBS),13)
        self.assertEqual(len(list(m.scenarios())),241)
        self.assertEqual(m.TRIALS,44344)

    def test_april_is_a_lot(self):
        z = np.ones((24,4))
        z[FLOW.index('2025-04'),1] = 13.
        z[FLOW.index('2025-05'),1] = 7.
        where = OBS.index('2025-05')
        before = m.contributions(z,m.POS,m.mapping('2025-04','mica')[0])
        after = m.contributions(z,m.POS,m.mapping('2025-05','mica')[0])
        self.assertEqual(before[where,9],20.)
        self.assertEqual(after[where,9],7.)
        self.assertEqual(after[where,3],13.)
        np.testing.assert_array_equal(np.delete(before,where,axis=0),np.delete(after,where,axis=0))
        keep = np.arange(22)!=where
        np.testing.assert_array_equal(m.contributions(z,m.POS[keep],m.mapping('2025-04','mica')[0]),
                                      before[keep])

    def test_shapes_and_direction(self):
        rng = np.random.default_rng(478)
        qty = rng.uniform(10.,100.,size=(24,4))
        data = {t:np.column_stack((z,z)) for t,z in zip(FLOW,qty,strict=True)}
        for start,k,d in m.scenarios():
            direct,signs = record_matrix(data,start,k,d)
            groups,ids = m.mapping(start,k)
            x = rng.uniform(0.,.4,size=(4+len(ids),2))
            z = np.column_stack([x.sum(1),x[:,1]])
            slow = np.sum(direct[0]*z,axis=(1,2))
            np.testing.assert_allclose(slow,m.contributions(qty,m.POS,groups)@x.ravel())
            A,b = m.structure(ids,d)
            checked = A@np.r_[x.ravel(),0.]-b
            np.testing.assert_allclose(checked[len(x):],(signs*z).sum((1,2)),atol=1.e-13)

    def test_primal_and_dual(self):
        q = np.full(22,12.)
        stock = np.ones(22)
        stock[2] = 9.
        flow = np.full((24,4),3.)
        seq = {t:np.column_stack([r,r]) for t,r in zip(FLOW,flow,strict=True)}
        direct = stock,stock,q,seq,0.
        a,b = m.system((stock,stock,q,flow,flow,m.POS),0.,'','fixed','')
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=OptimizeWarning)
            for j in (-1,2):
                trial = m.solve(a,b,np.arange(22)!=j,q)
                trial['omitted'] = '' if j<0 else OBS[j]
                self.assertEqual(verify_row(direct,*record_matrix(seq,'','fixed',''),trial),
                                 'possible' if j==2 else 'excluded')
                trial['lower'] += .1
                with self.assertRaises(ValueError):
                    verify_row(direct,*record_matrix(seq,'','fixed',''),trial)

    def test_release(self):
        result = m.validate(read(m.OUT))
        extra = deepcopy(result)
        extra['coefficients'] = [5]
        with self.assertRaises(ValueError):
            m.validate(extra)
        extra = deepcopy(result)
        extra['starts']['2025-04']['early'] = 7
        with self.assertRaises(ValueError):
            m.validate(extra)


if __name__=='__main__':
    cmd = argparse.ArgumentParser()
    cmd.add_argument('--study',type=Path,required=True)
    cmd.add_argument('--version',choices=['A','B'],required=True)
    cmd.add_argument('--dest',type=Path,required=True)
    args = cmd.parse_args()
    audit(args.study,args.version,args.dest)
