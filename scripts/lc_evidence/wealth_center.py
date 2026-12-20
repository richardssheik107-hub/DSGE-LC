"""Extra zero-risk expansion point for R26. The realized wealth state and parameters stay fixed."""
import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import reserved_guard as guard
from .record import require

SHIFT = .15


def centered(**design):
    """At the deterministic bond price beta, I and D can exchange an annuity.

    W's consumption, labor, F's collateral and aggregate resources are unchanged.
    Keep the economic parameters (including anchor_bonds) unchanged. The new
    center is used for coefficient construction only, never as an initial state.
    """
    m = guard.grid.rv.Reserved(**design)
    p = m.p
    change = np.array([0., -SHIFT, SHIFT, 0.])
    c = m.c0.consumption+(1-p.beta)*change
    bonds = m.s0.bonds+change
    require(min(c)>0 and min(bonds[:3]-p.debt_floors)>0 and
            np.max(abs(bonds-m.c0.next_bonds-change))<1e-14, 'Infeasible expansion')
    m.s0 = replace(m.s0,bonds=bonds.copy())
    m.c0 = replace(m.c0,next_bonds=bonds.copy(),consumption=c)
    m.anchor = dict(m.anchor,state=m.s0,choice=m.c0)
    m.center[11:14] = bonds[:3]
    m.positive_anchor[7:11] = c
    return m


def engine():
    mod = guard.engine()
    # The dynamically loaded solver has its own namespace, preserving the parent.
    mod.op = SimpleNamespace(Reserved=centered,b=guard.grid.rv.b)
    mod.FILES = [*mod.FILES,Path(__file__).resolve()]
    return mod


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    args = cli.parse_args()
    engine().solve(args.out,7,args.resume)
