"""Apply identical correlation and influence diagnostics to each matched stock path."""
from pathlib import Path

import numpy as np

from . import release_influence as observed, release_count as count
from .record import read, require

FILES = [*count.FILES, count.OUT, Path(__file__).resolve()]


def screen(p, q, label):
    market = count.validate(read(count.OUT))
    reference = observed.validate(read(observed.OUT))
    primary = reference['full']
    require(p.shape == q.shape and p.shape[1] == 34, 'Panel length')
    n = len(p)
    info = observed.concentration(p,q)
    trials = list(zip((False,True),(range(1,observed.PLAN['simulated']+1),observed.PLAN['blocks'])))
    rows = []
    checks = []
    for contiguous, cases in trials:
        for k in cases:
            name = ('block' if contiguous else 'any')+str(k)
            ref = next(r for r in reference['range'] if r['consecutive']==contiguous and r['k']==k)
            low, high, worst = [], [], []
            for start in range(0,n,64):
                part = slice(start,start+64)
                m,a,b,x,_ = observed.limits(p[part],q[part],k,contiguous)
                require(m == ref['count'], 'Same candidate sets')
                low.append(a)
                high.append(b)
                worst.append(x)
            low = np.concatenate(low)
            cut = np.vstack(worst)
            info[name] = low
            info[name+'_high'] = np.concatenate(high)
            info[name+'_includes_first'] = np.any(cut==0,axis=1)
            checks.append(low>=ref['low'])
            rows.append(dict(panel=label, n=n, rule=name, actual=ref['low'], median=np.median(low),
                             positive=int((low>0).sum()), as_high=int(checks[-1].sum()),
                             first=int(info[name+'_includes_first'].sum())))
    corr_match = info['r'] >= market['observed']
    stability = np.all(checks,axis=0)
    scale = (info['sd_p']>=primary['sd_p']) & (info['sd_q']>=primary['sd_q'])
    summary = dict(panel=label, n=n, positive=int((info['r']>0).sum()), median=np.median(info['r']),
                   at_least_market=int(corr_match.sum()), stable=int(stability.sum()),
                   both=int((stability & corr_match).sum()), amplitude=int(scale.sum()),
                   all_three=int((corr_match & stability & scale).sum()),
                   sd_p=np.median(info['sd_p']), sd_q=np.median(info['sd_q']),
                   peak_cross=np.median(info['peak_cross']), ranges=rows)
    details = [dict(panel=label,path=i,**{k:v[i] for k,v in info.items()}) for i in range(n)]
    return summary, details
