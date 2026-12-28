"""#714. Widen only the dynamic near-contract allowance on an installed D tree."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import dispatch_model, live_interest, live_limits, live_quota
from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_exposure_20261228.json'
FILES = list(dict.fromkeys([*dispatch_model.FILES, *live_quota.FILES, *live_limits.FILES,
                            *live_interest.FILES, REG, Path(__file__).resolve()]))


@contextmanager
def installed(t):
    """Report original and wider quantities without rebuilding the old hedge policy."""
    m = t.m
    require(read(REG)['id'] == 714 and live_quota.P['size'] == 'median'
            and t.mode == 'near' and getattr(t, 'kind', 'near') == 'near'
            and t.ix == 1 and not t.extra and t.closure == 'worker'
            and t.clock is m and 'recover' in vars(m) and 'conditions' in vars(m)
            and m.pickup_r == .5*m.e*(1.-m.late) and m.flex_k == m.u
            and m.title_excluded == 0. and not hasattr(m, 'guard_rho'),
            'Original i1_near BOTH installation required')
    previous = t.volume
    ratios = live_limits.sizes()
    median, maximum = ratios['near', 'median'], ratios['near', 'max']
    q = m.c0.q
    new = float(maximum*q)
    # Match the original Quota check in the presample's OI/output units.
    require(np.isfinite([q, median, maximum, previous, new, t.unit]).all()
            and min(q, t.unit, median, previous) > 0. and maximum > median
            and abs(previous/q-median) < 1.e-12 and new > previous,
            'Expected the original near median and a strictly higher presample maximum')
    try:
        t.volume = new
        yield dict(old=float(previous), new=new)
    finally:
        t.volume = previous
