"""#790. Expose individual shipments in the two-month #759 physical projection."""
from pathlib import Path

import numpy as np

from . import dispatch_pair_support as pair
from .record import require


FILES = list(dict.fromkeys([*pair.FILES, pair.PUBLIC, Path(__file__).resolve()]))
D = 36  # 14 original coordinates, 7 first Q, 7 first f, 7 second f, constant


def system(first, second, box, cap, s, t):
    """Rows act on [variables,1] with <=0. All quantities use the first parent's Q.

    The original 15-column system (including constant) embeds as old_rows @ head.
    v1 and v2 are signed changes from D in end-of-month free stock. Only the
    children of first draw s may revise production or shipments in month two.
    """
    require(cap in pair.CAP and all(isinstance(i, (int, np.integer)) and 0 <= i < 8
                                    for i in (s, t)), 'Original cap and two branch indices')
    rhs = pair.system(first, second, box, cap, True, s)(t)
    basis = np.eye(D)
    head = basis[[*range(14), -1]]
    u, e = head[0], head[-1]
    a = pair.data.A
    one = np.arange(8) != s
    two = np.arange(8) != t
    q1, f1, f2 = (np.empty((8, D)) for _ in range(3))
    q1[one], f1[one], f2[two] = basis[14:21], basis[21:28], basis[28:35]
    q1[s] = head[5]
    q2 = head[6:14].copy()
    # The two chosen inventory changes are original variables. On every
    # other branch use the actual quantity identity, not a restoration rule.
    available1 = q1 + (first['flex']-first['q'])[:, None]*e
    f1[s] = available1[s] - head[1]
    v1 = available1 - f1
    later = {k: v[s] for k, v in second.items()}
    available2 = a*v1[s] + q2 + (later['flex']-later['q'])[:, None]*e
    f2[t] = available2[t] - head[2]
    v2 = available2 - f2

    # Unselected first siblings keep every later D action. Their factory
    # floors already discount all descendants; ore floors have no such loss.
    # The chosen first branch uses current stock only, with all eight new
    # second decisions protected separately by their own continuation floors.
    mineral = np.minimum(first[cap][:, :2], first['own'][:, :2]+first['ore_floor'])
    upper = first['toll'] + first[cap][:, 2] + mineral.sum(1)
    floor = first['free_floor'].copy()
    floor[s] = first['free'][s]
    lo, hi = box
    plan1 = first['w'] @ q1
    # Original rows retain the second plan, chosen mineral draws and all
    # shared survey constraints. The extra rows exhibit the first-plan mix.
    rows = np.vstack((rhs @ head, first['batch'][one, None]*e-q1[one],
                      q1[one]-upper[one, None]*e, -f1, -f2, -v1-floor[:, None]*e,
                      -v2-later['free_floor'][:, None]*e,
                      lo[6]*u-plan1, plan1-hi[6]*u))
    require(np.isfinite(rows).all() and np.array_equal(v1[s], head[1])
            and np.array_equal(v2[t], head[2]), 'Finite embedding and exact selected stocks')
    return dict(rows=rows, head=head, q1=q1, f1=f1, v1=v1, q2=q2, f2=f2, v2=v2)
