"""#676. Closed market and booked-quantity bounds on one original month."""

from pathlib import Path

import numpy as np

# Load the shared empirical factory before the long shipment-audit chain.
from . import live_tree as _factory
from . import dispatch_gate_cohort as cohort
from .record import require


FILES = [*cohort.FILES, Path(__file__).resolve()]
FIELDS = ('qlo', 'qhi', 'slo', 'shi', 'plo', 'phi', 'floor', 'cap', 'offset',
          'slope', 'rush', 'shift', 'gtol', 'itol')
TERMS = (*FIELDS[8:], 'forward', 'err')
bands = cohort.gate.bands


def _price(lo, hi, forward, quote):
    low = np.full(forward.shape, lo[0])
    high = np.full(forward.shape, hi[0])
    if quote:
        basis = np.log(forward)
        low = np.maximum(low, basis-hi[3])
        high = np.minimum(high, basis-lo[3])
    plo, phi = np.exp(low), np.exp(high)
    # Strictly empty log intervals can round to one common price level.
    plo = np.where((low > high) & (plo == phi), np.nextafter(phi, np.inf), plo)
    return plo, phi


def rows(z, truth, arm, terms, quote):
    """Return closed LP bounds with each row using its original arm's parent.

    q and s are current production and closing physical stock divided by
    parent production. p is current spot divided by parent spot. The quoted
    numerator is ``forward`` = current futures price divided by parent spot,
    so the basis constraint uses log(forward / p). ``floor`` and ``cap``
    bound s from below and s-q from above. Inverted ranges are retained.
    """
    require(arm in cohort.ARMS and isinstance(quote, (bool, np.bool_)),
            'Registered arm and quote flag')
    z = np.asarray(z)
    require(z.ndim == 2 and len(z) > 0, 'One nonempty #668 month')
    n = len(z)
    ledger = bands._finite(z, (n, 15), 'All #668 title and dispatch fields')
    target = bands._finite(truth, (4,), 'One P, Q, stock and basis target')
    require(isinstance(terms, dict) and set(TERMS) <= terms.keys(), 'All carry terms for every branch')
    coefficients = {key: bands._finite(terms[key], (n,), 'Aligned finite carry terms') for key in TERMS}
    require((coefficients['forward'] > 0.).all() and all((coefficients[key] >= 0.).all()
            for key in ('gtol', 'itol', 'err')), 'Positive futures ratio and nonnegative error magnitudes')

    orders = cohort._orders(ledger, arm, 'booked')
    opening = ledger[:, 8]
    lo, hi, _, _ = bands._log_band(target)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        lower, upper = np.exp(lo[1:3]), np.exp(hi[1:3])
        qlo = np.maximum(lower[0], orders['q_floor'])
        qhi = np.full(n, upper[0])
        slo, shi = opening*lower[1], opening*upper[1]
        plo, phi = _price(lo, hi, coefficients['forward'], quote)
        floor = orders['stock_floor']
        cap = cohort.A*opening-orders['gate_floor']
    require(all(np.isfinite(values).all() and (values > 0.).all() for values in
                (qlo, qhi, slo, shi, plo, phi)) and np.isfinite(floor).all() and np.isfinite(cap).all(),
            'Finite positive market endpoints and finite physical constraints')
    result = dict(qlo=qlo, qhi=qhi, slo=slo, shi=shi, plo=plo, phi=phi, floor=floor, cap=cap)
    result.update({key: coefficients[key].copy() for key in FIELDS[8:]})
    return result
