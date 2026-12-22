"""Independent level checks for 76, including both sides of the inventory Euler equation."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import operating_paths as op, stock_adjust as sa
from .record import require

FILES = list(dict.fromkeys([*op.FILES, *sa.FILES, Path(__file__).resolve()]))


def audit(m, x, policy, today=None):
    x = np.atleast_2d(x)
    z = policy(x) if today is None else today
    y = m.successors(x, z)
    n, w = y.shape[:2]
    flat = y.reshape(-1, m.ns)
    f = policy(flat)

    def reuse(points):
        require(np.array_equal(points, flat), 'Successors changed')
        return f

    k = m.factor * m.c0.spot / m.c0.q
    for i, item in enumerate(op.au.audit(m, x, reuse, z)):
        r = item['raw'].copy()
        idx = slice(i*w, i*w+w)
        stock = z['inv'][i]
        change = stock - x[i, 18]
        next_change = f['inv'][idx] - stock
        price = m.p.beta * (z['consumption'][i, 1] / f['consumption'][idx, 1])**m.p.gamma[1]
        spending = k * change * change / 2
        gap = r['stock_interior'] + k * (change - m.prob @ (price * next_change))
        r['stock_interior'] = gap
        r['E24.inventory.dual_violation'] = min(0., gap)
        r['E24.inventory.complementarity'] = gap * stock
        r['E33.budget_I'] += spending
        r['E38.final_resources_redundant_audit'] -= spending
        r['I_transition'] = max(abs(y[i, :, 18] - stock))
        r['current_cost_I'] = z['adjustment'][i] - spending
        r['next_cost_I'] = max(abs(f['adjustment'][idx] - k * next_change**2 / 2))
        r['current_marginal_I'] = z['adjust_deriv'][i] - k * change
        r['next_marginal_I'] = max(abs(f['adjust_deriv'][idx] - k * next_change))
        require(np.isfinite(list(r.values())).all(), 'Nonfinite residual')
        key = max(r, key=lambda name: abs(r[name]))
        yield dict(item, peak=float(abs(r[key])), binding=key, raw={a: float(b) for a, b in r.items()},
                   inventory=float(gap), resource=float(r['E38.final_resources_redundant_audit']))


def replay():
    module = op.replay()
    module.au = SimpleNamespace(audit=audit, two_step=op.au.old.two_step)
    module.FIELDS = [*op.FIELDS, 'adjustment']
    return module
