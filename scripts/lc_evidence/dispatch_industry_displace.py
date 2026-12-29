"""Same-address price shifts with fixed physical growth and two fixed opening contracts."""
from pathlib import Path

import numpy as np

from .record import ROOT, require

FILES = [Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_industry_displace.py']
EPS = 1.e-10
BAND = .01


def _direction(x):
    return (x > EPS).astype(int) - (x < -EPS).astype(int)


def _reaches_sign(x, target, lower, upper):
    """The sign interval is open for either nonzero sign and closed for zero."""
    if target > EPS:
        return upper > EPS-x
    if target < -EPS:
        return lower < -EPS-x
    return (lower <= EPS-x) & (upper >= -EPS-x)


def bounds(actual, model):
    """Return one Boolean per unchanged address for each case and scoring rule.

    Columns are p, q, i, b, near move, far move. Only the first four have
    directional restrictions. A shift adds delta to both leg moves. It also
    adds delta to p in 'prices', or to the current rolling basis in 'legs'.
    Both assume the previous calendar quotes and previous spot are fixed.
    'band' is magnitude only. 'close' requires one common shift meeting both
    the magnitude and directional conditions. 'qi' scores only q and i.
    """
    a, m = np.asarray(actual), np.asarray(model)
    require(a.shape == (6,) and m.shape in ((64, 6), (512, 6))
            and a.dtype.kind in 'iuf' and m.dtype.kind in 'iuf'
            and np.isfinite(a).all() and np.isfinite(m).all(),
            'Finite log changes at the original six coordinates and all addresses')
    a, m = a.astype(float), m.astype(float)
    difference = a-m
    direction = _direction(m[:, :4]) == _direction(a[:4])
    band = np.abs(difference) <= BAND
    result = {}
    for name, index in (('qi', slice(1, 3)), ('raw', slice(None))):
        hit = direction[:, index].all(1)
        fit = band[:, index].all(1)
        result[name+'_direction'] = hit
        result[name+'_band'] = fit
        result[name+'_close'] = hit & fit

    for name, shifted, fixed in (('prices', 0, 3), ('legs', 3, 0)):
        # All moved coordinates admit delta in [actual-model-BAND, actual-model+BAND].
        centres = difference[:, [shifted, 4, 5]]
        lower = centres.max(1)-BAND
        upper = centres.min(1)+BAND
        # With no magnitude band, the one movable signed column is unrestricted.
        hit = result['qi_direction'] & direction[:, fixed]
        fit = result['qi_band'] & band[:, fixed] & (lower <= upper)
        sign = _reaches_sign(m[:, shifted], a[shifted], lower, upper)
        result[name+'_direction'] = hit
        result[name+'_band'] = fit
        result[name+'_close'] = hit & fit & sign
    return result
