"""#734. Production error = plan gap + discrepancy in implementation."""
from pathlib import Path
from itertools import combinations

import numpy as np

from .record import ROOT, require

REG = ROOT/'references/lc_evidence_dispatch_production_errors_20261229.json'
FILES = [REG, Path(__file__).resolve()]


def calculate(data):
    truth, estimate = data['actual'][:,1], data['mean'][:,1]
    ann, internal = data['plan'], data['model_plan']
    observed, fitted = truth-ann, estimate-internal
    gap, execution = internal-ann, fitted-observed
    residual = estimate-truth
    np.testing.assert_allclose(gap+execution, residual, atol=1.e-12, rtol=0.)
    p = data['production']
    q1, half, h, width = (p[k] for k in ('q1','q1_half','h','h_half'))
    require(all(a.shape == (22,) and np.isfinite(a).all() for a in (q1, half, h, width))
            and np.all((q1 > half) & (half > 0.) & (h > width) & (width > 0.)),
            'Positive printed levels and admissible display half-steps')
    lo, hi = np.log((q1-half)/(h+width)), np.log((q1+half)/(h-width))
    np.testing.assert_allclose(np.log(q1/h), observed, atol=1.e-10, rtol=0.)
    require(np.all(lo <= observed) and np.all(observed <= hi), 'Common denominator cancels')
    prob, low, high, any_neg, all_pos = [], [], [], [], []
    for i,(branch, plan) in enumerate(zip(data['branches'], data['branch_plan'], strict=True)):
        g = branch[:,1]-plan
        require(g.shape == (len(branch),) and abs(g.mean()-fitted[i])<1.e-10,
                'Matched plan and realization at each address')
        prob.append(np.mean(g>0.))
        a,b = np.quantile(g, [.1,.9], method='inverted_cdf')
        low.append(a)
        high.append(b)
        any_neg.append(g.min()<0.)
        all_pos.append(g.min()>0.)
    prob = np.asarray(prob)
    def measure(mask):
        def avg(v):
            return float(v[mask].mean())
        def count(v):
            return int(np.count_nonzero(v[mask]))
        directions = np.sign(truth)
        return dict(n=count(mask), d_hits=count(np.sign(estimate)==directions),
                    plan_hits=count(np.sign(ann)==directions),
                    d_rmse=float(np.sqrt(avg(residual**2))),
                    announcement_rmse=float(np.sqrt(avg(observed**2))),
                    bias=avg(residual), plan_bias=avg(gap), implementation_bias=avg(execution),
                    plan_mse=avg(gap**2), implementation_mse=avg(execution**2),
                    cross=2.*avg(gap*execution), d_above=count(fitted>0.),
                    observed_above=count(observed>0.), observed_below=count(observed<0.),
                    certain_above=count(lo>0.), certain_below=count(hi<0.),
                    any_below=count(np.array(any_neg)), always_above=count(np.array(all_pos)),
                    predicted_positive=avg(prob), implementation_brier=avg((prob-(observed>0.))**2),
                    inside80=count((low<=observed)&(observed<=high)),
                    possible80=count((low<=hi)&(high>=lo)))
    q1 = np.array([int(d[-2:])<=3 for d in data['dates']])
    require(len(q1)==22 and q1.sum()==6, 'Calendar target quarter')
    def rms(x):
        return np.sqrt(np.mean(x*x))
    diffs = [rms(np.delete(residual,pair))-rms(np.delete(observed,pair))
             for pair in combinations(range(22),2)]
    return dict(all=measure(q1|~q1), first_quarter=measure(q1), remaining=measure(~q1),
                leave_two=dict(n=len(diffs), model_worse=int(np.count_nonzero(np.array(diffs)>0.)),
                               minimum=float(min(diffs)), maximum=float(max(diffs))))


def check(d):
    for scope, n in (('all',22),('first_quarter',6),('remaining',16)):
        s=d[scope]
        require(s['n']==n and np.isfinite(list(s.values())).all()
                and abs(s['bias']-s['plan_bias']-s['implementation_bias'])<1.e-12
                and abs(s['d_rmse']**2-s['plan_mse']-s['implementation_mse']-s['cross'])<1.e-12,
                'Complete joint error identity')
        require(0<=s['certain_above']<=s['observed_above']<=n-s['observed_below']
                and 0<=s['certain_below']<=s['observed_below'] and
                0<=s['inside80']<=s['possible80']<=n and 0<=s['d_hits']<=n
                and 0<=s['plan_hits']<=n and 0<=s['always_above']<=s['d_above']<=n
                and s['any_below']+s['always_above']<=n and
                0.<=s['predicted_positive']<=1. and 0.<=s['implementation_brier']<=1.,
                'Plan and implementation rates')
    for key,v in d['all'].items():
        a,b=d['first_quarter'][key],d['remaining'][key]
        if type(v) is int:
            require(v==a+b, 'Partition of counts')
        else:
            power = 2 if key.endswith('_rmse') else 1
            require(abs(22*v**power-6*a**power-16*b**power)<1.e-10,'Partition of moments')
    l=d['leave_two']
    require(set(l) == {'n', 'model_worse', 'minimum', 'maximum'}
            and type(l['n']) is int and l['n'] == 231
            and type(l['model_worse']) is int and 0 <= l['model_worse'] <= l['n']
            and np.isfinite([l['minimum'], l['maximum']]).all() and l['minimum'] <= l['maximum']
            and (l['minimum'] > 0.) == (l['model_worse'] == l['n'])
            and (l['maximum'] > 0.) == (l['model_worse'] > 0), 'All two-month omissions')
