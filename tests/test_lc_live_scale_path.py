"""#426. Artificial checks plus an optional scalar audit of the authorized files."""
import argparse
import calendar
import csv
from copy import deepcopy
from itertools import combinations, product
from math import exp, fsum, log, sqrt
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import live_scale_path as m
from scripts.lc_evidence.record import digest, months, read, require


class ScalePath(unittest.TestCase):
    def test_change_is_not_calendar_adjusted_twice(self):
        days = np.log(np.array([31.,28.,31.,30.,31.,30.]))
        monthly = .04*np.arange(6)+days
        b,y,_,err,_ = m.projection(monthly,days,4,'daily',3)
        self.assertAlmostEqual(b,.04)
        np.testing.assert_allclose(y,monthly,atol=1.e-12)
        np.testing.assert_allclose(err,0.,atol=1.e-12)
        for kind,target in [('calendar',.04), ('flat',np.diff(monthly))]:
            a = m.projection(monthly,days,4,kind,3)
            np.testing.assert_allclose(a[3],target)

    def test_frozen_endpoint_not_rebased_to_last_actual(self):
        y = np.array([0.,0.,3.,4.,10.])
        b,level,*_ = m.projection(y,np.zeros(len(y)),3,'monthly',2)
        self.assertAlmostEqual(b,1.5)
        self.assertAlmostEqual(level[2],2.5)
        y[3:] += 900.
        b2,level2,*_ = m.projection(y,np.zeros(len(y)),3,'monthly',2)
        self.assertEqual(b2,b)
        np.testing.assert_array_equal(level2,level)

    def test_rounding_shares_entry_and_training_month(self):
        lo = np.array([-.6,.5,1.,2.])
        hi = lo+[.3,.4,.3,.1]
        coef = m.projection(lo,np.zeros(4),3,'monthly',2)[2][2]
        limits = m.bounds(coef,lo,hi)
        vertices = [np.dot(coef,z) for z in product(*zip(lo,hi))]
        np.testing.assert_allclose(limits,[min(vertices),max(vertices)])
        self.assertEqual(m.rms_box(np.array([-.25]),np.array([.1])),[0.,25.])

    def test_cancellation_between_lines(self):
        q = np.array([[1.,2.,3.],[2.,1.,3.],[2.,3.,1.]])
        u = np.full_like(q,.4)
        a = m.components(q,u,np.ones(3))
        np.testing.assert_allclose(a[:,:,0].sum(1),0.,atol=1.e-12)
        np.testing.assert_allclose(a[:,:,2],0.)
        self.assertAlmostEqual(a[0,2,0],0.)
        self.assertGreater(a[0,0,0],0.)

    def test_certified_aggregates_and_early_scope(self):
        result = m.validate(read(m.OUT))
        self.assertEqual(result['editions']['closed'],169)
        self.assertEqual(result['editions']['overlap_months'],41)
        broken = deepcopy(result)
        broken['results']['16']['daily']['early']['actual'] = 1.
        with self.assertRaises(ValueError):
            m.validate(broken)
        broken = deepcopy(result)
        broken['results']['16']['daily']['slope'] += .01
        with self.assertRaises(ValueError):
            m.validate(broken)


def table(path,h):
    require(digest(path)==h,'Archive SHA256')
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def slope(x):
    """All pair differences; no call to any trend fitting function in #425 or #426."""
    pairs = list(combinations(range(len(x)),2))
    return fsum((j-i)*(x[j]-x[i]) for i,j in pairs)/sum((j-i)**2 for i,j in pairs)


def mean(x):
    return fsum(x)/len(x)


def rms(x):
    return sqrt(mean([z*z for z in x]))


def lmean(a,b):
    return a if a==b else (a-b)/log(a/b)


def scale(row,offset=0.):
    return [100.*float(row[r+'_t'])/(float(row[r+'_pct'])+offset)
            for r in ('sc','mica','salt')]


def check_archive(study,folder,version):
    public = read(m.OUT)
    require(read(folder/'audit.json')==public,'Published report')
    original = study/'真实校准_20261225'/('工艺'+version)
    source = read(m.ROUTES)['local_sha256']
    r,e = [table(original/k,source[k]) for k in ('routes.csv','editions.csv')]
    posters = study/'实据校核_20261225'/('续期排产复核'+version)/'c1/paired.csv'
    k = read(m.PLAN)['cases'][1]['local_sha256']['paired.csv']
    keep = {x['month'] for x in table(posters,k) if x['tape']=='0' and x['issue'][:10]<x['quote']}
    labels = months('2023-01','2026-06')
    days = [calendar.monthrange(*map(int,k.split('-')))[1] for k in labels]
    require([z['month'] for z in r]==labels,'Original monthly levels')
    ids = dict(review=list(range(16,33)),later=list(range(33,42)),
               early=[j for j,t in enumerate(labels) if t in keep])
    require(len(ids['early'])==13,'Strict notice window')
    a = [scale(z) for z in r]
    total = [fsum(v) for v in a]
    series = [log(x) for x in total]
    date = [log(n) for n in days]
    raw = [log(total[i]/total[i-1]) for i in range(1,42)]
    lo,hi = [[log(fsum(scale(z,v))) for z in r] for v in (.5,-.5)]
    data = {name:table(folder/name,h) for name,h in public['local_sha256'].items()}
    paths = {(int(z['train']),z['method'],z['month']):z for z in data['paths.csv']}
    require(len(paths)==len(data['paths.csv'])==208,'Path count')
    errors = []
    def same(v,target):
        change = abs(float(v)-target)
        require(change <= 5.e-11*max(1.,abs(target)), 'Independent arithmetic')
        errors.append(change/max(1.,abs(target)))

    def pp(v):
        return round(v*100,2)

    for n in [16,7,12]:
        start = 16-n
        for model in (('daily','monthly','calendar','flat') if n==16 else ('daily','monthly')):
            summary = public['results'][str(n)][model]
            base = date if model in ('daily','calendar') else [0.]*42
            trend = model in ('daily','monthly')
            levels = [v-h for v,h in zip(series,base)]
            b = slope(levels[start:16]) if trend else 0.
            require(round(b*100,4)==summary['slope'],'Training slope')
            last = mean(levels[start:16])+b*(n-1)/2 if trend else levels[15]
            deriv = [slope([float(i==j) for i in range(start,16)]) if trend else 0.
                     for j in range(42)]

            def witness(first, final, upper):
                # Evaluate the actual endpoint path at corner utilization rates
                # instead of reusing values of individual error bounds.
                chosen = []
                for i in range(42):
                    grad = int(i==final)-int(i==first)-(final-first)*deriv[i]
                    chosen.append((hi[i] if (grad>0.)==upper else lo[i])-base[i])
                k = slope(chosen[start:16]) if trend else 0.
                return chosen[final]-chosen[first]-(final-first)*k

            err,level_err,bands = {},{},{}
            for i in range(16,42):
                z = paths[n,model,labels[i]]
                expect = b+base[i]-base[i-1]
                fitted = base[i]+last+b*(i-15)
                level_err[i] = series[i]-fitted
                err[i] = raw[i-1]-expect
                bands[i] = [witness(i-1,i,upper) for upper in (False,True)]
                require(int(z['early'])==(i in ids['early']),'Unbridged month mask')
                for field,target in dict(trend=b,actual=total[i],fitted=exp(fitted),measured=raw[i-1],
                                         mapped=expect,error=err[i],level_error=level_err[i],
                                         cumulative=fsum(err.values()),low=bands[i][0],high=bands[i][1]).items():
                    same(z[field],target)
            for part,idx in ids.items():
                reported = summary[part]
                require(reported['n']==len(idx) and reported['rms']==pp(rms([err[i] for i in idx]))
                        and reported['mae']==pp(mean([abs(err[i]) for i in idx])), 'Monthly losses')
                if n==16:
                    lower = [0. if bands[i][0]<=0<=bands[i][1] else min(map(abs,bands[i])) for i in idx]
                    upper = [max(map(abs,bands[i])) for i in idx]
                    require(reported['rms_box']==[pp(rms(lower)),pp(rms(upper))],'Monthly error bounds')
                if part!='early':
                    observed = log(total[idx[-1]]/total[idx[0]-1])
                    residual = fsum(err[i] for i in idx)
                    require((reported['actual'],reported['mapped'],reported['gap'])==
                            (pp(observed),pp(observed-residual),pp(residual)), 'Contiguous cumulative')
                    if trend:
                        require(pp(rms([level_err[i] for i in idx]))==reported['log_level_rms'],'Unreset levels')
                    if n==16:
                        require(reported['gap_box']==[pp(witness(idx[0]-1,idx[-1],j)) for j in (False,True)],
                                'Cumulative endpoints')
            if n==16 and model=='daily':
                result = summary['since_training']
                require(result['gap']==pp(fsum(err.values())) and
                        result['gap_box']==[pp(witness(15,41,j)) for j in (False,True)], 'Entire path')

    part = {(z['route'],z['month']):z for z in data['contributions.csv']}
    require(len(part)==len(data['contributions.csv'])==123,'Routes')
    x = [total[i]/days[i] for i in range(42)]
    for j,key in enumerate(('sc','mica','salt')):
        scale_part = [v[j]/nd for v,nd in zip(a,days)]
        contrib,rate,output = [0.],[0.],[0.]
        for i in range(1,42):
            old,new = scale_part[i-1],scale_part[i]
            denom = lmean(x[i],x[i-1])
            contrib.append((new-old)/denom)
            rate.append(log(float(r[i-1][key+'_pct'])/float(r[i][key+'_pct']))*lmean(new,old)/denom)
            output.append(contrib[-1]-rate[-1])
        annual = {}
        for field,seq in (('gap',contrib),('rate',rate),('daily_output',output)):
            annual[field] = slope([fsum(seq[:i+1]) for i in range(16)])
        expected = annual['gap']
        for i in range(1,42):
            z = part[key,labels[i]]
            for field,value in dict(x=contrib[i],output=output[i],rate=rate[i],
                                    expected=expected,gap=contrib[i]-expected).items():
                same(z[field],value)
        published = public['route'][key]
        require(published['pre_slope_part']==round(100*expected,4),'Line slope')
        for group in ('review','later'):
            v = published[group]
            idx = ids[group]
            for field,seq in (('gap',contrib),('rate',rate),('daily_output',output)):
                require(v[field]==pp(fsum(seq[i] for i in idx)-len(idx)*annual[field]),'Route contribution')
            require(v['actual']==pp(fsum(contrib[i] for i in idx)),'Route total')

    alts = {(z['month'],z['report']):z for z in data['vintages.csv']}
    require(len(alts)==len(data['vintages.csv'])==169, 'All admissible editions')
    selection = {k:[] for k in labels}
    for z in e:
        month = z['month']
        if z['issue'][:7]<=month or z['status']=='incomplete':
            continue
        item = alts[month,z['report']]
        val = log(fsum(scale(z))/days[labels.index(month)])
        same(item['daily_log'],val)
        selection[month].append((z['issue'],z['report'],val))
    require(len(e)==210 and sum(len(v) for v in selection.values())==169,'Edition eligibility')
    b = slope([log(v) for v in x[:16]])
    for label,how in [('earliest',min),('latest',max)]:
        test = slope([how(selection[t])[-1] for t in labels[:16]])
        require(public['editions'][label+'_difference_below_0.01pp']==(abs(test-b)<1.e-4),
                'Revision sensitivity')
    print('Independent scalar checks',len(errors),'peak scaled difference',max(errors))


if __name__=='__main__':
    if '--local' in sys.argv:
        p = argparse.ArgumentParser()
        p.add_argument('--local',type=Path,required=True)
        p.add_argument('--study',type=Path,required=True)
        p.add_argument('--version',choices=['A','B'],required=True)
        args = p.parse_args()
        check_archive(args.study,args.local,args.version)
    else:
        unittest.main()
