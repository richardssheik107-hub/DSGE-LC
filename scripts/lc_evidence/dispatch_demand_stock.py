"""Plant-stock accounting for the matched demand contrasts in #641."""
from pathlib import Path

import numpy as np

from .record import ROOT, require


REG = ROOT / 'references/lc_evidence_dispatch_demand_panel_20261228.json'
FILES = [REG, Path(__file__).resolve()]
TOL = 1.e-10
FIELDS = ('plant_stock', 'held_old', 'q', 'ds', 'picked', 'inv', 'earmarked', 'client', 'held')


def _levels(x, z, survival, advance):
    stocks = {name: np.asarray(z[name]) for name in FIELDS}
    require(all(a.shape == (len(x),) and np.isrealobj(a) and np.isfinite(a).all()
                for a in stocks.values()), 'One finite real stock or flow per address')

    # Inherited free stock and the old paid lot survive once. The inherited
    # advance was already divided by survival when reserved for today's due lot.
    inherited = survival * (x[:, 18] + stocks['held_old']) + advance * x[:, 19]
    return np.column_stack((stocks['plant_stock'], inherited, stocks['q'], -stocks['ds'],
                            -stocks['picked'], stocks['inv'], stocks['earmarked'] + stocks['client'],
                            stocks['held']))


def ledger(t, x0, z0, x1, z1):
    """Return high-minus-low model levels and the largest raw accounting error.

    Columns are plant stock, surviving opening stock, production, negative
    flexible dispatch, negative contract pickup, closing free stock, closing
    reserves including customer material, and paid stock awaiting pickup.
    The caller supplies identical addresses under the two initial demand signs.
    """
    low, high = (np.asarray(x) for x in (x0, x1))
    require(low.ndim == 2 and low.shape == high.shape and low.shape[1] == 27 and len(low) > 0
            and all(np.isrealobj(x) and np.isfinite(x).all() for x in (low, high)),
            'Matched finite 27-column dispatch states')
    survival, advance = t.m.p.inventory_survival, t.m.e
    require(0 < survival <= 1 and 0 <= advance <= 1, 'Dispatch survival and advance shares')
    lo = _levels(low, z0, survival, advance)
    hi = _levels(high, z1, survival, advance)
    values = hi - lo
    require(all(np.isfinite(a).all() for a in (lo, hi, values)), 'Finite native stock arithmetic')

    # Check both submitted levels as well as the contrast. Equal errors in
    # the two branches would cancel if we audited just the difference.
    error = max(float(np.max(np.abs(rows[:, 0] - rows[:, start:stop].sum(axis=1))))
                for rows in (lo, hi, values) for start, stop in ((1, 5), (5, 8)))
    require(error <= TOL, 'Plant-stock flow and composition identities')
    return values, error
