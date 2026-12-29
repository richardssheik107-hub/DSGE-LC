"""#733. Exact scores for intact four-variable histories. No simulated re-draws."""
from datetime import date
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from .record import ROOT, read, require

REG = ROOT/'references/lc_evidence_dispatch_forecast_20261229.json'
FILES = [REG, Path(__file__).resolve()]
TOL = 1.e-12
POINTS = ('model', 'conditional_mean', 'simple', 'zero')
WINDOWS = ('fixed8', 'calendar', 'upper', 'strict', 'month_upper', 'month_strict')


def metrics(a, y, scale):
    """V-statistic, including diagonal draws. Component CRPS via sorted ranks."""
    n = len(a)
    require(n and a.shape == (n, 4) and y.shape == (4,) and scale.shape == (4,)
            and np.isfinite(a).all() and np.isfinite(y).all() and
            np.isfinite(scale).all() and min(scale) >= 0., 'Finite forecast, truth and nonnegative scales')
    z = a-y
    mean = a.mean(0)
    v = mean-y
    miss = np.linalg.norm(z, axis=1).mean()
    half = pdist(a).sum()/n**2
    sq = v**2
    ranked = np.sort(a, axis=0)
    crps = np.abs(z).mean(0)-(2*np.arange(n)+1-n)@ranked/n**2
    lo, hi = ranked[[int(np.ceil(.1*n))-1, int(np.ceil(.9*n))-1]]
    positive = (a > 0.).mean(0)
    hit = np.sign(mean) == np.sign(y)
    close = (abs(v) <= .01) & hit
    signs = np.sign(a) == np.sign(y)
    scaled = None
    if np.all(scale > 0.):
        scaled = np.linalg.norm(z/scale, axis=1).mean()-pdist(a/scale).sum()/n**2
    out = dict(n_scenarios=n, distance=miss, half_spread=half, energy=miss-half, scaled=scaled,
               crps=crps, brier=(positive-(y > 0.))**2, positive=positive, observed=(y > 0.),
               coverage=(lo <= y) & (y <= hi), width=hi-lo, square=sq,
               direction=hit, joint_sign=hit.all(), joint_close=close.all(),
               probability=((abs(z) <= .01) & signs).all(axis=1).mean(),
               point=np.linalg.norm(v))
    out['omit'] = np.array([np.linalg.norm(np.delete(z, k, axis=1), axis=1).mean()
                            -pdist(np.delete(a, k, axis=1)).sum()/n**2 for k in range(4)])
    return out


def fraction(x):
    x = np.asarray(x)
    return x.tolist() if x.ndim else float(x)


def pool(scores):
    require(len(scores) > 0, 'No empty panels')
    scaled = [s['scaled'] for s in scores]
    missing = scaled[0] is None
    require(all((m is None) == missing for m in scaled), 'One reference scale per pooled panel')
    values = {k: np.mean([s[k] for s in scores], axis=0) for k in scores[0] if k != 'scaled'}
    values['rmse'] = np.sqrt(values.pop('square'))
    values['scaled'] = None if missing else np.mean(scaled)
    return {k: None if m is None else fraction(m) for k, m in values.items()}


def compare(s, base):
    a, b = np.array([r['energy'] for r in s]), np.array([r['energy'] for r in base])
    require(a.ndim == 1 and len(a) and a.shape == b.shape, 'Compare the same ordered scoring months')
    d = a-b
    left = (sum(d)-d)/(len(d)-1) if len(d) > 1 else None
    return dict(delta=float(d.mean()), win=int((d < -TOL).sum()), loss=int((d > TOL).sum()),
                tie=int((abs(d) <= TOL).sum()), leave_one=None if left is None else
                [float(left.min()), float(left.max())])


def masks(data):
    months = [date.fromisoformat(d + '-01') for d in data['dates']]
    month = np.array([12*d.year+d.month for d in months])
    eligible = month[:, None]-month[None, :] >= 2
    fixed = np.broadcast_to(np.arange(22) < 8, (22, 22)) & (np.arange(22)[:, None] >= 8)
    choices = dict(fixed8=fixed, calendar=eligible, upper=data['valid_upper'],
                   strict=data['valid'], month_upper=data['valid_month_upper'],
                   month_strict=data['valid_month'])
    require(len(month) == 22 and np.all(np.diff(month) > 0)
            and all(m.shape == (22, 22) and m.dtype == bool and not np.any(m & ~eligible)
                    for m in choices.values()), 'Date-safe lag and fixed-window membership')
    require(all(not np.any(choices[s] & ~choices[u]) for s,u in (
        ('strict','upper'), ('month_strict','month_upper'))), 'Strict releases must be in the upper mask')
    return choices


def calculate(d):
    plan = read(REG)
    y, w = d['actual'], d['w']
    require(plan['id'] == 733 and plan['fixed'] == 8 and plan['tail'] == 14
            and plan['band'] == .01 and w.shape == y.shape == (22, 4)
            and d['dates'][0] == '2024-08' and d['dates'][7:9] == ('2025-03', '2025-05')
            and d['dates'][-1] == '2026-06' and np.array_equal(w[:, 2:], np.zeros((22, 2))),
            'Frozen original calendar and rules')
    err = y-w
    scale = np.sqrt((err[:8]**2).mean(0))
    zero_scale = [field for field, value in zip(plan['order'], scale, strict=True) if value == 0.]
    windows = masks(d)
    out = {k: {} for k in (*POINTS, *WINDOWS)}
    for i in range(22):
        points = [d['branches'][i], d['mean'][[i]], w[[i]], np.zeros((1, 4))]
        np.testing.assert_allclose(points[0].mean(0), points[1][0], atol=TOL, rtol=0.)
        for name, a in zip(POINTS, points, strict=True):
            out[name][i] = metrics(a, y[i], scale)
        if i >= 8:
            for name, mask in windows.items():
                if mask[i].any():
                    out[name][i] = metrics(w[[i]]+err[mask[i]], y[i], scale)
    def both(sample):
        cand = list(sample.values())
        ref = [out['model'][i] for i in sample]
        return dict(n=len(cand), score=pool(cand), matched_model=pool(ref),
                    vs_model=compare(cand, ref)) if cand else dict(n=0)
    tail = {k: both({i:r for i,r in sample.items() if i >= 8}) for k,sample in out.items()}
    result = dict(full={k: pool(list(out[k].values())) for k in POINTS}, tail=tail,
                  clock={key:dict(possible=int(windows['calendar'][8:].sum()),
                                  used=int(window[8:].sum()),
                                  fixed_unverified=int((windows['fixed8'] & ~window).sum()))
                         for key,window in windows.items()})
    if zero_scale:
        result['zero_scale'] = zero_scale
    return result


def check(score):
    zero_scale = score.get('zero_scale', [])
    fields = {'full', 'tail', 'clock'}
    require(set(score) == (fields | {'zero_scale'} if zero_scale else fields)
            and type(zero_scale) is list and zero_scale == [k for k in read(REG)['order'] if k in zero_scale]
            and set(score['full']) == set(POINTS) and set(score['tail']) == set((*POINTS, *WINDOWS))
            and set(score['clock']) == set(WINDOWS), 'All rules and any zero reference scales')
    clock = score['clock']
    possible = clock['calendar']['used']
    fixed = 112
    require(clock['fixed8']['used'] == fixed and clock['fixed8']['fixed_unverified'] == 0
            and clock['calendar']['fixed_unverified'] == 0, 'All fixed reference months')
    for row in clock.values():
        require(set(row) == {'possible', 'used', 'fixed_unverified'}
                and all(type(v) is int for v in row.values()), 'Count dated training draws')
        verified = fixed-row['fixed_unverified']
        require(row['possible'] == possible and 0 <= verified <= fixed
                and 0 <= row['used']-verified <= possible-fixed, 'Training eligibility counts')
    for strict, upper in (('strict','upper'), ('month_strict','month_upper')):
        require(clock[strict]['used'] <= clock[upper]['used']
                and clock[strict]['fixed_unverified'] >= clock[upper]['fixed_unverified'],
                'Strict versus upper release coverage')
    def validate(p):
        require((p['scaled'] is None) == bool(zero_scale)
                and all(np.isfinite(v).all() and np.min(v) >= -TOL
                        for k,v in p.items() if k != 'scaled' or v is not None) and
                abs(p['energy']+p['half_spread']-p['distance'])<TOL and
                p['point']<=p['distance']+TOL and p['joint_close']<=p['joint_sign']<=1.
                and p['joint_sign']<=min(p['direction'])+TOL and p['n_scenarios']>=1.
                and all(np.shape(p[k]) == (4,) and max(p[k])<=1.+TOL for k in
                        ('brier','coverage','direction','observed','positive'))
                and 0.<=p['probability']<=1., 'Valid exact forecast scores')
    for k,p in score['full'].items():
        validate(p)
    for k,row in score['tail'].items():
        n = row['n']
        require(type(n) is int and 0<=n<=14 and (k not in (*POINTS, 'fixed8','calendar') or n==14),
                'Paired scoring months')
        if not n:
            require(row == dict(n=0) and clock[k]['used'] == 0, 'No scoring without scenarios')
            continue
        c,m,d = row['score'],row['matched_model'],row['vs_model']
        validate(c)
        validate(m)
        if n==14:
            require(m==score['tail']['model']['score'], 'Same complete model comparator')
        counts = [d[t] for t in ('win', 'loss', 'tie')]
        require(set(d) == {'delta', 'win', 'loss', 'tie', 'leave_one'}
                and abs(c['energy']-m['energy']-d['delta']) < TOL
                and all(type(v) is int and v >= 0 for v in counts) and sum(counts) == n,
                'Paired win, loss and tie counts')
        limits = d['leave_one']
        require(limits is None if n == 1 else
                type(limits) is list and len(limits) == 2 and np.isfinite(limits).all()
                and limits[0] <= limits[1] and limits[0]-TOL <= d['delta'] <= limits[1]+TOL,
                'Paired influence bounds')
        if k in WINDOWS:
            require(abs(n*c['n_scenarios']-score['clock'][k]['used'])<TOL, 'Each dated error once')
