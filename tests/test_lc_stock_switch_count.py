"""Portable algebra and fingerprint checks. Local verifier additionally reads every saved witness."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import stock_switch_count as sc
from scripts.lc_evidence.record import read, rows, require


class Bounds(unittest.TestCase):
    def test_combined_signs(self):
        # x+y<=1. Each individual amount can reach 1, jointly no more than 1/2.
        p=(np.array([0.,0.,1.]),np.array([[1.,1.,0.],[1.,0.,-1.]]),
           np.array([1.,0.]),np.zeros((1,3)),np.zeros(1))
        R=np.array([[1.,0.,0.],[0.,1.,0.]])
        x,y,g=sc.margin(p,R)
        self.assertAlmostEqual(y,.5)
        self.assertLessEqual(g,1.e-8)
        self.assertAlmostEqual(min(R@x),.5)

    def test_free_share(self):
        # When a * S = .57065 X, h or e must reach .427533.. holding the other at .25.
        p=.57065
        h=(p-.25)/.75
        self.assertAlmostEqual(h+(1.-h)*.25,p)
        self.assertAlmostEqual(.25+.75*h,p)

    def test_release(self):
        v=sc.validate(read(sc.OUT))
        for k,counts in [('all',[9,14,0,0,12]),('late',[4,6,0,0,5])]:
            a=v['by'][k]['0']
            self.assertEqual([a['signs'][m]['min_off'] for m in sc.PLAN['books']],counts)
            self.assertGreater(a['shares']['reference']['low'],.74)
            self.assertLess(a['shares']['reference']['high'],.75)
            for param in ['urgent','early']:
                self.assertFalse(a['thresholds']['seller/'+param]['exists'])
                self.assertTrue(a['thresholds']['partial/'+param]['exists'])
        self.assertEqual(v['by']['late']['0']['signs']['partial_closed']['min_off'],5)

    def test_tamper(self):
        v=read(sc.OUT)
        v['by']['all']['0']['signs']['partial']['forced']=[]
        with self.assertRaises(ValueError):
            sc.validate(v)


def reconstruct(z,vec,mode,h,cap,ratios,weight=None):
    n,k=z['Y'].shape
    cal=vec[:k]
    i,f,b=vec[k:k+3*n].reshape(3,n)
    c=vec[k+3*n:-2]
    y=z['Y']@cal
    q=z['Q']@cal
    L=.75*c[1:]+.25*c[:-1]
    fresh=L[:-1]-.99*f[:-1]
    batch=f+np.r_[.75*c[0]*(1-cap),fresh]
    D=q[1:]+.99*i[:-1]-batch[1:]-i[1:]
    X=D+L[:-1]
    index=h*(D+fresh)-.99*i[:-1]
    checks=[min(vec),min(z['rhs']-z['B']@cal),min(q-batch),min(D),min(X-b[1:]),
            min(.99*f-.25*L),min(cap*L-.99*f),min((1-h)*(D+fresh)-.5*fresh),
            (z['cap']-batch[:,None]*np.array([.3,.1,.1])).min()]
    checks.append(-max(abs(y-i-f-b)))
    if mode in ('single','partial_closed'):
        checks.append(-max(b))
    if mode!='single':
        low,high=z['N'].T
        bot=i+.5*f if mode=='seller' else i
        top=i+f if mode in ('partial','partial_closed') else bot if mode=='seller' else y
        checks.extend([min(top-low),min(high-bot)])
        if weight is not None:
            index=np.r_[index,i+f+weight*b-low]
    if mode=='wide_panel':
        checks.append(min(q*ratios-i))
    if mode in sc.PLAN['roles']:
        checks.extend([min(i-ratios[0]*q),min(ratios[1]*q-i),min(f-ratios[2]*q),min(ratios[3]*q-f)])
    require(min(checks)>-1.e-7,'Feasible dated flows')
    return index,max(b)


def ipm(p):
    t,m,b,c,d=p
    r=linprog(t,m,b,c,d,method='highs-ipm',options=dict(primal_feasibility_tolerance=1.e-9,
              dual_feasibility_tolerance=1.e-9))
    require(r.success,r.message)
    return float(r.fun)


def local(base, folder):
    v=sc.validate(read(sc.OUT))
    require(read(folder/'audit.json')==v,'Archive != public')
    report={k:rows(folder/k,h) for k,h in v['local_sha256'].items()}
    def key(r):
        return r['window'],int(r['offset']),r['group'],r['model']
    series=defaultdict(list)
    for r in report['monthly.csv']:
        series[key(r)].append(r)
    traces=defaultdict(list)
    for r in report['bounds.csv']:
        traces[key(r)].append(r)
    vectors={(*key(r),r['case']): np.array(json.loads(r['vector'])) for r in report['primal.csv']}
    require(len(vectors)==len(report['primal.csv']),'Duplicate witness')
    limit=read(sc.sb.OUT)['panel_peak']
    err=[]
    for window,span in sc.sb.WINDOWS.items():
        for label in sc.PLAN['labels']:
            z=sc.sb.data(base,label,*span)
            res=v['by'][window][str(label)]
            for mode,summary in res['signs'].items():
                k=window,label,'signs',mode
                (t,m,b,c,d),r=sc.fixed(z,mode,limit)
                hi,lo=[],[]
                for row,month,vec in zip(series.pop(k),z['months'][1:],r['rush_index'],strict=True):
                    require(row['date']==month,'Calendar label')
                    lo.append(ipm((vec,m,b,c,d)))
                    hi.append(-ipm((-vec,m,b,c,d)))
                    err.extend([abs(float(row['low'])-lo[-1]),abs(float(row['high'])-hi[-1])])
                least=np.where(np.array(hi)<0,-1.,1.)
                most=np.where(np.array(lo)>0,1.,-1.)
                dates=np.array(z['months'][1:])
                require(summary['forced']==list(dates[least<0]) and summary['positive']==list(dates[most>0]),
                        'Wrong implied signs')
                for case,s,g in zip(('min_off','max_off','peak_floor'),(least,most,least),
                                    [*summary['joint_margin'],0.],strict=True):
                    index,peak=reconstruct(z,vectors.pop((*k,case)),mode,.25,.25,limit)
                    if case=='peak_floor':
                        require(min(s*index)>-1.e-7,'Weak closure')
                        err.append(abs(peak-summary['peak_min_off']))
                    else:
                        require(min(s*index)>1.e-7,'Non-strict sign vector')
                        err.append(abs(min(s*index)-g))
                err.append(abs(ipm((t,m,b,c,d))-summary['min_peak']))
                for signs,goal in [(least,'peak_min_off'),(most,'peak_max_off')]:
                    p=(t,np.vstack([m,-signs[:,None]*r['rush_index']]),np.r_[b,np.zeros(len(hi))],c,d)
                    err.append(abs(ipm(p)-summary[goal]))
            for group in ('shares','thresholds'):
                for name,result in res[group].items():
                    k=window,label,group,name
                    log=traces.pop(k)
                    require(len(log)==result['calls'] and all(float(r['gap'])<=1.e-7 for r in log),
                            'Trace mismatch')
                    mode,_,knob=name.partition('/')
                    ratio=v['bands'][sc.PLAN['roles'][mode]] if mode in sc.PLAN['roles'] else limit
                    for case,bound in [('left','low'),('right','high')]:
                        a=result[bound]
                        h=a if knob=='urgent' else .25
                        cap=a if knob=='early' else .25
                        index,_=reconstruct(z,vectors.pop((*k,case)),mode,h,cap,ratio,
                                            a if group=='shares' else None)
                        err.append(abs(min(index)-result[case+'_gap']))
    require(not vectors and not series and not traces and max(err)<1.e-7,'Local replay mismatch')
    print({k:len(a) for k,a in report.items()},'max discrepancy',max(err))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--local',type=Path,nargs=2,required=True)
    local(*parser.parse_args().local)
