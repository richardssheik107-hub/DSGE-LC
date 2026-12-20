"""Solve the two missing one-change policies, using the existing T6 engine.

No switches are thrown during evaluation. '100' retains line adjustment only,
'010' retains project adjustment only. No month-internal revision in either.
"""
import argparse
import importlib.util
from pathlib import Path

from . import operating_jets as original, line_factorial as factorial
from .record import require

CASES = ['100','010']
FILES = list(dict.fromkeys([*original.FILES,*factorial.FILES,factorial.OUT,Path(__file__).resolve()]))


def engine(name):
    require(name in CASES,'Only separated decisions')
    spec = importlib.util.spec_from_file_location(__package__+'._separated_engine',original.__file__)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    obj.CASE = factorial.make(name)
    obj.FILES = FILES
    return obj


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--name',choices=CASES,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    args = cli.parse_args()
    engine(args.name).solve(args.out,6,args.resume)
