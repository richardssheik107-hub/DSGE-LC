"""#641. Matched-address worker cash and closing bond-face decomposition."""
from pathlib import Path

import numpy as np

from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_demand_panel_20261228.json'
FILES = [REG, Path(__file__).resolve()]
TOL = read(REG)['threshold']


def _real(a, shape):
    data = np.asarray(a)
    require(data.shape == shape and data.dtype.kind in 'fiu' and np.isfinite(data).all(),
            'Finite matched real worker accounts')
    return data.astype(float, copy=False)


def _account(x, z, n, floor):
    inherited = _real(x, (n, 27))[:, 11]
    w, hours, price = (_real(z[k], (n,)) for k in ('w', 'nw', 'bond_price'))
    consumption = _real(z['consumption'], (n, 4))[:, 0]
    face = _real(z['next_bonds'], (n, 4))[:, 0]
    require(min(w.min(), hours.min(), consumption.min(), price.min()) > 0.,
            'Positive wages, hours, consumption and bond prices')
    require(np.all(face > floor), 'Strict worker margin on dynamic and terminal #613 nodes')
    budget = inherited + w*hours - consumption - price*face
    return (inherited, w, hours, consumption, price, face), float(np.max(np.abs(budget)))


def ledger(t, x0, z0, x1, z1):
    """One layer, high minus low initial demand, before any averaging.

    Columns 0:3 are log changes of wages, hours and worker consumption.
    Column 3 is the closing face change. Columns 4:9 decompose it into
    inherited face, wages, hours, consumption and price conversion. Column
    9 is the low-demand closing slack in face units. The caller matches
    histories and verifies the transmission of face balances across layers.
    """
    n = len(x0)
    floor = float(t.m.p.debt_floors[0])
    require(n > 0 and np.isfinite(floor), 'Nonempty layer and worker face floor')
    with np.errstate(over='raise', divide='raise', invalid='raise'):
        low, err0 = _account(x0, z0, n, floor)
        high, err1 = _account(x1, z1, n, floor)
        lag, dw, dh, dc, dq, db = (b-a for a, b in zip(low, high, strict=True))
        w, hours, q, face = (.5*(low[j]+high[j]) for j in (1, 2, 4, 5))
        logs = [np.log(high[j])-np.log(low[j]) for j in (1, 2, 3)]
        pieces = np.column_stack((lag, hours*dw, w*dh, -dc, -face*dq))/q[:, None]
        values = np.column_stack((*logs, db, pieces, low[5]-floor))
        error = max(err0, err1, float(np.max(np.abs(pieces.sum(axis=1)-db))))
    require(np.isfinite(values).all() and np.isfinite(error) and error <= TOL,
            'Both worker budgets and their five-part difference must close at every address')
    return values, error
