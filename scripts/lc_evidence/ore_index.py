"""Isolated competitive spot- or forward-indexed ore settlement experiment."""
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import operating_jets as jets
from .record import require

FILES = [*jets.FILES,Path(__file__).resolve()]
RATES = [0.,.25,.5,1.,1.5,2.]
REFERENCES = ['spot','forward']


class Linked(jets.sr.Starts):
    def __init__(self,reference,rate):
        super().__init__(dict(jets.CASE))
        require(reference in REFERENCES and rate in RATES,'Index or loading')
        self.reference = reference
        self.rate = rate
        self.pay = rate*self.p.m_bar/self.c0.spot

    def recover(self,x,y,h):
        z = super().recover(x,y,h)
        # Operator settles on each completed tonne. Existing client materials
        # and fees are separate. W holds the domestic input supplier's claim.
        unit = self.pay*(z[self.reference]-self.c0.spot)
        payment = unit*z['q']
        transfer = payment/z['bond_price']
        z['next_bonds'][:,0] += transfer
        z['next_bonds'][:,1] -= transfer
        z.update(index_fee=unit,transfer=payment,paid=z['m']+unit)
        return z

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        v = super().conditions(x,a,f,scaled,probabilities).reshape(len(x),self.nu)
        v[:,3] -= a['index_fee']/(self.c0.spot if scaled else 1.)
        return v.ravel()


def engine(reference,rate):
    """Own module instance. Retain the original joint consumption and portfolio solver."""
    spec = importlib.util.spec_from_file_location(__package__+'._linked_engine',jets.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CASE = dict(jets.CASE,index=reference,rate=float(rate))
    mod.FILES = FILES
    mod.sr = SimpleNamespace(Starts=lambda case:Linked(case['index'],case['rate']))
    original = mod.state_terms
    require(list(mod.KEEP[10:12])==[11,12],'Owner coordinates')

    def terms(m,n,price_only=False):
        ctx = original(m,n)
        y = mod.coefs(m.real,n)
        ref = 4 if m.reference=='spot' else 5
        require(m.positive_anchor[ref]==m.c0.spot,'Index level')
        unit = m.p.m_bar*m.rate*y[ref]
        transfer = unit*ctx['q']*(1+y[6])**(-1)/m.positive_anchor[6]
        ctx['nxt'][10] += transfer/m.widths[11]
        ctx['nxt'][11] -= transfer/m.widths[12]
        ctx['static'][3] -= unit
        return ctx

    mod.state_terms = terms
    return mod


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--reference',choices=REFERENCES,required=True)
    cli.add_argument('--rate',type=float,required=True)
    cli.add_argument('--order',type=int,required=True)
    cli.add_argument('--resume',action='store_true')
    a = cli.parse_args()
    engine(a.reference,a.rate).solve(a.out,a.order,a.resume)
