"""#377. Unit-consistent one-sided quantities; no assumptions on realized hedge shares."""
from pathlib import Path
from statistics import median

import numpy as np

from .record import ROOT, VERIFY, months, read, require

DOC = ROOT/'references/lc_evidence_live_interest_20261225.json'
ADD = DOC.with_name('lc_evidence_live_interest_prior_20261225.json')
REG = DOC.with_name('lc_evidence_live_interest_data_20261225.json')
OUT = VERIFY/DOC.name
EARLY = VERIFY/ADD.name
P = read(DOC)
START = months(*read(ADD)['months'])
FILES = [DOC, ADD, EARLY, Path(__file__).resolve()]


def ratio(h, q):
    """Current I, D, F positions in underlying quantity units, divided by current Q.

    Net within each sector first. For three zero-sum sectors, the maximum absolute
    sector position equals the one-sided sum. A tape of exposures is not an OI series.
    """
    a, y = np.asarray(h, dtype=float), np.asarray(q, dtype=float)
    require(a.ndim >= 1 and a.shape[-1] == 3 and y.shape in [(), a.shape[:-1]] and
            np.isfinite(a).all() and np.isfinite(y).all() and np.min(y) > 0, 'Current h and q')
    absolute = np.abs(a)
    net = absolute.sum(axis=-1)*.5
    require((np.abs(a.sum(axis=-1)) <= P['tolerance']).all() and
            (np.abs(net-absolute.max(axis=-1)) <= P['tolerance']).all(), 'Zero net exposure')
    result = net/y
    return float(result) if result.ndim == 0 else result


def prior():
    """Public #379 scale scenarios. n refers to complete observations in the 9-month window."""
    a = read(EARLY)
    for key in ['near', 'strip', 'listed']:
        x = a[key]
        require(x['available'] == len(START) == x['n']+len(x['missing']) and
                x['incomplete'] == bool(x['missing']) and 0 < x['min'] <= x['median'] <= x['max']
                and set(x['missing']) <= set(START), 'Early summary')
    return a


def combine(values, listed):
    """M+1...M+11, with structural nonlisting distinct from an absent daily bar."""
    require(len(values) == len(listed) == 11 and all(
        v is None or (isinstance(v, int) and v >= 0 and live)
        for v, live in zip(values, listed, strict=True)), 'Board')
    current = [v for v, live in zip(values, listed, strict=True) if live]
    missing = current.count(None)
    total = sum(current) if current and not missing else None
    return dict(near=values[0], strip=total if len(current) == 11 else None, listed=total,
                missing=missing, not_listed=11-len(current))


def describe(panel, dates, field, unit):
    missing = [t for t in dates if panel[t][field] is None]
    v = [panel[t][field]/panel[t][unit] for t in dates if t not in missing]
    return dict(min=min(v, default=None), median=median(v) if v else None, max=max(v, default=None),
                n=len(v), available=len(dates), incomplete=bool(missing), missing=missing)


def before(panel):
    x = {k: describe(panel, START, k, 'primary') for k in ['near', 'strip', 'listed']}
    x['absent_leg_count'] = {t: panel[t]['not_listed'] for t in START}
    recorded = prior()
    for k in ['near', 'strip', 'listed']:
        # The pre-window record summed normalized legs, here the lot counts are summed first.
        for p in ['min', 'median', 'max']:
            require(abs(x[k][p]-recorded[k][p]) < 1.e-13, 'Early arithmetic')
            x[k][p] = recorded[k][p]
    require(all(panel[t]['missing'] == 0 for t in START) and x == recorded, 'Early OI scale')
    return x
