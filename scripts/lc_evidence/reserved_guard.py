"""Separate high-order sensitivity chosen by active-set support, never by price fit."""
import argparse
import importlib.util
from pathlib import Path

from . import reserved_grid as grid
from .record import read, require


def choose():
    # Fix order parameters and news from the original plan. Move down one
    # preset step at a time if the inherited active set cannot cover 69 months.
    chosen = grid.SCOPE['chosen']
    cases = grid.validate(read(grid.OUT))['cases']
    key = lambda t:t['design']['advance']
    allowed = [c for c in cases if key(c)<=chosen['advance'] and key(c)>0
               and dict(c['design'],advance=chosen['advance'])==chosen
               and c['support']['min_relevant']>0 and c['branch']=='interior']
    require(allowed,'No supported alternative')
    return max(allowed,key=key)['design']


def engine():
    # A separate namespace keeps the reference specification and hashes fixed.
    path = Path(__file__).with_name('reserved_jets.py')
    spec = importlib.util.spec_from_file_location(__package__+'._support_solver',path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CASE = choose()
    mod.FILES = list(dict.fromkeys([*mod.FILES,*grid.FILES,grid.OUT,Path(__file__).resolve()]))
    return mod


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    opt = cli.parse_args()
    solver = engine()
    print(solver.CASE,flush=True)
    solver.solve(opt.out,7,opt.resume)
