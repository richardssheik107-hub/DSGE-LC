"""Portable slope invariants and independent licensed-origin reconstruction of #451."""
import argparse
from copy import deepcopy
from datetime import date,timedelta
from itertools import product
from math import log
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_execution_slope as src
from scripts.lc_evidence.record import digest,mapped,months,read,require,rows


class Execution(unittest.TestCase):
    def test_cancellation(self):
        u = dict(prior=100,prior_half=10,reported=112,actual_half=2,planned=110,plan_half=1)
        a,b,w,k = src.execution(u,log(1.2))
        self.assertAlmostEqual(w,log(1.2/1.12))
        self.assertAlmostEqual(a[0],log(1.2*90/111))
        self.assertAlmostEqual(b[0],log(110/111))
        self.assertAlmostEqual(b[-1],log(114/109))
        self.assertEqual(k,2)
        u['prior_half'] = 0
        c,d,_,_ = src.execution(u,log(1.2))
        np.testing.assert_array_equal(b,d)
        self.assertGreater(c[0],a[0])

    def test_enumerated_extrema(self):
        rng = np.random.default_rng(451)
        x,z,b,h = rng.normal(size=(4,8))
        y = np.stack([b-abs(h),b,b+abs(h)],axis=1)
        candidates = np.array([y[np.arange(8),idx] for idx in product([0,2],repeat=8)])
        for approach in ['origin','intercept']:
            r = src.measure(x,z,y,np.zeros(8),approach)
            A = x if approach=='origin' else x-np.mean(x)
            C = z if approach=='origin' else z-np.mean(z)
            for key,coef in [('x',A),('z_part',C),('residual_part',A-C)]:
                limits = candidates@coef/(A@A)
                self.assertAlmostEqual(min(limits),r[key+'_lo'])
                self.assertAlmostEqual(max(limits),r[key+'_hi'])

    def test_loss(self):
        x = np.arange(-5.,6.)
        a = np.sin(x)
        for direction in (1,-1):
            y = direction*.8*x + .5 + a
            e = src.measure(x,x*x,np.repeat(y[:,None],3,axis=1),a,'origin')
            k = e['x_threshold']
            self.assertAlmostEqual(np.linalg.norm(y-k*x),np.linalg.norm(y))
            self.assertGreater(np.linalg.norm(y-(k+.01)*x),np.linalg.norm(y))
            self.assertAlmostEqual(e['x_gain'],1.-np.linalg.norm(y-.5*k*x)**2/(y@y))
            self.assertEqual(e['x_gain']>0,direction==1)

    def test_no_calendar_bridging(self):
        group = [dict(prev=a,month=b) for a,b in [(i,i+1) for i in range(12) if i!=5]]
        levels = {k:[r['month'] for r in z] for a,k,z in src.samples(group) if a=='level'}
        self.assertEqual(len(levels[4]),9)
        self.assertEqual(len(levels[5]),10)
        self.assertEqual(len(levels[6]),10)
        self.assertNotIn(7,levels[6])
        self.assertIn(7,levels[5])

    def test_public(self):
        v = src.validate(read(src.OUT))
        self.assertEqual(v['replicas'],['A','B'])
        z = v['cases']['spot_close']['early']
        self.assertAlmostEqual(z['primary_same_intercept']['x']['rho'],.098,places=3)
        self.assertAlmostEqual(z['survey_same_intercept']['x']['rho'],.205,places=3)
        for groups in v['cases'].values():
            for window,results in groups.items():
                for row in results.values():
                    self.assertGreaterEqual(row['n'],9)
                    for a in src.SLOPES:
                        if window!='early':
                            self.assertEqual(set(row[a]['change']),{'both','precision_both'})
        fake=deepcopy(v)
        fake['cases']['spot_close']['early']['survey_same_origin']['z_part']['beta'] += .5
        with self.assertRaises(ValueError):
            src.validate(fake)


def close(a,b):
    require(abs(float(a)-float(b))<=1.e-10,'Independent check failed')


def observations(study,version,archive):
    """Reparse original announcement ledger, daily files and monthly process quantities."""
    from tests.test_lc_live_prequote import reconstruct
    base = study/'实据校核_20261225'
    issues = mapped(rows(base/('排产'+version)/'issues.csv'),'target')
    gross = reconstruct(study,version,archive)
    labels = [m for m in months('2024-08','2026-06') if m!='2025-04']
    recovered = {}
    for key in product(['spot','wind'],['close','settle']):
        selected = [t for t in gross if (t['spot'],t['quote'])==key]
        result = {}
        for month,r in zip(labels,selected,strict=True):
            previous = (date.fromisoformat(month+'-01')-timedelta(days=1)).strftime('%Y-%m')
            issue = issues[month]
            primary = np.exp(r['outcomes'][1])
            def interval(value,width):
                a,d = float(issue[value]),float(issue[width])
                return a-d,a,a+d
            actual = interval('reported','actual_half')
            prior = interval('prior','prior_half')
            planned = interval('planned','plan_half')
            U = [log(primary*a/b) for a,b in zip(prior,planned[::-1],strict=True)]
            V = [log(a/b) for a,b in zip(actual,planned[::-1],strict=True)]
            F,H,K = r['anchors']
            x = r['outcomes'][0]-log(F)
            result[month]=dict(month=month,prev=previous,x=x,same=log(H/F),next=log(K/F),
                    primary=U,survey=V,wedge=log(primary*prior[1]/actual[1]),
                    valid=r['valid'],early=True,initial=r['initial'],extension=r['extension'],clean=r['clean'])
        recovered[key] = result
    return recovered


def audit_slope(sample,row):
    """Centered coefficients from all pairwise differences, not fitted means."""
    obs = [r[row['scope']] for r in sample]
    n = len(obs)
    Y = np.asarray(obs)
    y = Y[:,1]
    X = np.array([r['x'] for r in sample])
    Z = np.array([r[row['leg']] for r in sample])
    W = np.array([r['wedge'] for r in sample])
    origin = row['variant']=='origin'
    def diff(x):
        return x if origin else x[:,None]-x[None,:]
    def dot(a,b):
        return np.sum(diff(a)*diff(b))
    def bound(name,a,d):
        # Signed weights equal the sum of the coefficients in all ordered pairs.
        w = a if origin else 2*diff(a).sum(1)
        for positive,key in [(False,'_lo'),(True,'_hi')]:
            edge = np.where((w>0)==positive,Y[:,2],Y[:,0])
            close(dot(a,edge)/d,row[name+key])
    require(n==int(row['n']) and len({r['month'] for r in sample})==n,'Distinct outcomes')
    for k,h in [('x',X),('z',Z),('residual',X-Z)]:
        den = dot(h,h)
        b = dot(h,y)/den
        close(b,row[k])
        close(dot(h,W)/den,row[k+'_scope'])
        close(dot(h,y)/np.sqrt(den*dot(y,y)),row[k+'_alignment'])
        close(0. if origin else np.mean(y-b*h),row[k+'_intercept'])
        bound(k,h,den)
        if origin:
            equal = max(b,0.)
            close(2*equal,row[k+'_threshold'])
            close(1.-np.sum((y-equal*h)**2)/np.sum(y*y),row[k+'_gain'])
            for flag,test in [('same',h*y>1.e-12),('opposed',h*y< -1.e-12),
               ('ties',abs(h*y)<=1.e-12),('certain_plus',np.all(h[:,None]*Y>1.e-12,axis=1)),
               ('certain_minus',np.all(h[:,None]*Y< -1.e-12,axis=1))]:
                close(np.sum(test),row[k+'_'+flag])
        if k!='x':
            close(dot(h,y)/dot(X,X),row[k+'_part'])
            close(dot(h,X)/dot(X,X),row[k+'_price'])
            bound(k+'_part',h,dot(X,X))


def audit(study,v,folder,archive):
    cert = src.validate(read(folder/'audit.json'))
    if src.OUT.exists():
        require(dict(cert,replicas=['A','B'])==read(src.OUT),'Public receipt')
    internal = {k:rows(folder/k,h) for k,h in cert['local_sha256'].items()}
    prior = src.previous.validate(read(src.previous.OUT))
    require(all(digest(archive/k)==h for k,h in prior['local_sha256'].items()),'Original #449 replay')
    raw = observations(study,v,archive)
    p = internal['pairs.csv']
    require(len(p)==88,'Date coverage')
    for row in p:
        r = raw[row['spot'],row['quote']][row['month']]
        require(str(r['valid'])==row['valid'] and r['prev']==row['prev'],'Usable quote or prior')
        for k in ('x','same','next','wedge'):
            close(r[k],row[k])
        for key in ('primary','survey'):
            for i,tag in enumerate(('_lo','','_hi')):
                close(r[key][i],row[key+tag])
    for name,count in cert['checks'].items():
        results = internal[name+'.csv']
        expected = set()
        for key,rows_by_date in raw.items():
            for g in ('early','initial','extension','clean'):
                eligible = [r for r in rows_by_date.values() if r['valid'] and r[g]]
                for leg,scope in product(('same','next'),('primary','survey')):
                    case = (key,g,leg,scope)
                    expected.add((*case,'full',''))
                    for r in eligible:
                        expected.add((*case,'change',r['month']))
                        for k in (r['month'],r['prev']):
                            expected.add((*case,'level',k))
        require(len(results)==len(expected)==count,'Every exclusion')
        for row in results:
            key = row['spot'],row['quote']
            group,k,omission = row['group'],row['removed'],row['omission']
            expected.remove((key,group,row['leg'],row['scope'],omission,k))
            subset = [r for r in raw[key].values() if r['valid'] and r[group]
                       and r['month']!=k and (omission!='level' or r['prev']!=k)]
            audit_slope(subset,row)
            if omission=='full':
                body = cert['cases']['_'.join(key)][group]['_'.join((row['scope'],row['leg'],name))]
                for field in src.SLOPES:
                    close(body[field]['beta'],round(float(row[field]),3))
                    for j,e in enumerate(('_lo','_hi')):
                        close(body[field]['precision'][j],round(float(row[field+e]),3))
        require(not expected,'Unexpected trace')
    print('Independent raw tape and slope check passed',v,sum(cert['checks'].values()))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=['A','B'],required=True)
    cli.add_argument('--folder',type=Path,required=True)
    cli.add_argument('--archive',type=Path)
    argv=cli.parse_args()
    audit(argv.study,argv.version,argv.folder,
          argv.archive or argv.study/'实据校核_20261225'/('公告前更新'+argv.version))
