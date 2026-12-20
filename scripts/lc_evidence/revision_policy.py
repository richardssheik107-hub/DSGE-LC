"""Solve the separate all-real-news revision design at unchanged nominal costs.

Pointwise minimization is exact here only because collateral stays slack and
the remaining binary collateral shock does not affect the decision rule.
"""
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from . import operating_jets as original
from .record import require

sr = original.sr
CASE = dict(original.CASE,known=[0,1,2],ratio=1.)
FILES = [*original.FILES,Path(__file__).resolve()]


class Revised(sr.Starts):
    def __init__(self,case):
        require(case==CASE and list(sr.designs())[116]==case,'Only #116')
        super().__init__(case)
        self.h = case['ratio']
        self.before_k = self.k
        self.k = self.before_k*self.h/(1+self.h)

    def recover(self,x,y,h):
        z = super().recover(x,y,h)
        z['revision'] = (z['q']+self.h*x[:,17])/(1+self.h)
        return z


def engine():
    spec = importlib.util.spec_from_file_location(__package__+'._revised_engine',original.__file__)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    obj.sr = SimpleNamespace(Starts=Revised)
    obj.CASE = CASE
    obj.FILES = FILES
    return obj


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--order',type=int,required=True)
    cli.add_argument('--resume',action='store_true')
    engine().solve(**vars(cli.parse_args()))
