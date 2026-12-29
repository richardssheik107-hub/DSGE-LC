"""#878. Keep third-date spot supports privately beside their signed inputs."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_industry_payoff as payoff
from .record import ROOT, digest, read, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_payoff_span_20261229.json'
FILES = [*payoff.FILES, REG, Path(__file__).resolve()]
roll = payoff.roll
save = roll.old.save


def signature():
    require(read(REG)['id']==878, 'Payoff span design')
    return roll.spot.c.issue.basis.canonical(fingerprints(FILES))


def home(lab):
    require(lab.is_absolute() and not lab.resolve().is_relative_to(ROOT),'Private directory')
    return lab/'夜间_20261229'/'结算支持878'


def run(lab,edition,lane):
    code = signature()
    data = payoff.build(lab,edition,lane)
    records = {d:{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in row.items()}
               for d,row in data.items()}
    require(code==signature() and tuple(records)==payoff.DAYS, 'Full stable payoffs')
    path = home(lab)/f'{edition}{lane}.json'
    save(path,dict(code=code,lane=lane,days=records))
    print(edition,lane,len(records),digest(path),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda z:Path(z).resolve(),required=True)
    p.add_argument('--lane',type=int,choices=range(8),required=True)
    p.add_argument('--edition',choices=('A','B'),required=True)
    args = p.parse_args()
    run(args.lab,args.edition,args.lane)
