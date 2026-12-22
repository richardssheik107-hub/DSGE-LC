"""Additional expansion at another deterministic ownership distribution for the same economy."""
import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import wealth_tail_runs as runs
from .record import close, require

FILES = [*runs.FILES,Path(__file__).resolve()]
SHIFT = .5


def reference(name):
    rd = runs.dp.rd
    require(name in runs.PLAN['names'],'Version')
    return rd.Dispatch(rd.design(name)) if name=='split' else runs.dr.pool.cp.Separate(runs.dr.pool.cp.CASE)


def shifted(name):
    m = reference(name)
    # Move on the deterministic steady-wealth manifold. Keep productive
    # decision rules, wealth floors, wages, W and F consumption unchanged.
    old = m.c0.consumption.copy()
    gap = SHIFT*old[1]/(1-m.p.beta)
    move = gap*np.array([0.,-1.,1.,0.])
    m.s0 = replace(m.s0,bonds=m.s0.bonds+move)
    m.c0 = replace(m.c0,next_bonds=m.c0.next_bonds+move,consumption=old+(1-m.p.beta)*move)
    m.anchor = dict(m.anchor,state=m.s0,choice=m.c0)
    m.positive_anchor[7:11] = m.c0.consumption
    m.center[11:14] = m.s0.bonds[:3]
    close(m.c0.consumption[1],(1-SHIFT)*old[1],1.e-13)
    close(float(sum(m.c0.consumption)-sum(old)),0.,1.e-13)
    close(float(sum(m.s0.bonds)),0.,1.e-13)
    require(min(m.c0.consumption)>0 and min(m.s0.bonds[:3]-m.p.debt_floors)>0,'Local domain')
    return m


def engine(name):
    driver = runs.dp.rd.engine(name) if name=='split' else runs.dr.pool.cp.engine()
    driver.sr = SimpleNamespace(Starts=lambda _:shifted(name))
    driver.CASE = dict(driver.CASE,reference_fraction=SHIFT)
    driver.FILES = FILES
    return driver


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--name',choices=runs.PLAN['names'],required=True)
    cli.add_argument('--resume',action='store_true')
    args = cli.parse_args()
    engine(args.name).solve(args.out,6,args.resume)
