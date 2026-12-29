"""#791. Release all month-two shipments, holding 56 off-path outputs fixed."""
from pathlib import Path

import numpy as np

from . import dispatch_commit_balance as previous
from .record import require


FILES = list(dict.fromkeys([*previous.FILES, Path(__file__).resolve()]))
D = previous.D + 7*8
PREVIOUS = np.eye(D)[[*range(previous.D-1), -1]]
PREVIOUS.flags.writeable = False


def system(first, second, box, cap, s, t):
    """Affine expressions in first-parent output units. Last column is constant.

    An old expression embeds as expr @ PREVIOUS. Columns 35:91 are shipments
    ordered by first child (skipping s) and then second child, both ascending.
    The actual first and second decisions are still indexed by s and (s,t).
    """
    # Replace the continuation floor before constructing either the #759
    # plan projection or the #790 sibling rows. With current free only,
    # q_D - free_D - f_D = batch - .99*free_open <= batch. The resulting
    # lower plan screen is implied by the current free and batch constraints.
    # Ore floors remain unchanged because the 56 production vectors are fixed.
    now = dict(first, free_floor=first['free'])
    old = previous.system(now, second, box, cap, s, t)
    head, q1, f1, v1 = (old[key] @ PREVIOUS for key in ('head', 'q1', 'f1', 'v1'))
    unit = head[-1]
    other = np.arange(8) != s
    q2 = second['q'][..., None]*unit
    f2 = np.empty((8, 8, D))
    q2[s] = old['q2'] @ PREVIOUS
    f2[s] = old['f2'] @ PREVIOUS
    f2[other] = np.eye(D)[previous.D-1:-1].reshape(7, 8, D)
    # On the other branches the output change vanishes. One signed v1[i]
    # is inherited by all eight successors including the entire surviving stock.
    v2 = np.empty_like(f2)
    v2[s] = old['v2'] @ PREVIOUS
    v2[other] = (previous.pair.data.A*v1[other, None, :]
                 + second['flex'][other, :, None]*unit - f2[other])
    floors = second['free_floor'][other, :, None]*unit
    rows = np.vstack((old['rows'] @ PREVIOUS, -f2[other].reshape(-1, D),
                      -(v2[other]+floors).reshape(-1, D)))
    require(D == 92 and np.isfinite(rows).all() and np.isfinite(q2).all(),
            'Eight first and sixty-four second actions')
    return dict(rows=rows, head=head, q1=q1, f1=f1, v1=v1, q2=q2, f2=f2, v2=v2)
