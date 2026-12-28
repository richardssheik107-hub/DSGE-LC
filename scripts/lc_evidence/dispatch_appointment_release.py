"""#705. Signed fixed-reference four-step comparison."""
import argparse
from pathlib import Path
from . import dispatch_booking_release as prior
from .record import ROOT, require, read, write_json

PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_appointment_20261228.json'
REG=prior.solve.REG[705]
FILES=[*prior.FILES,Path(__file__).resolve()]


def verify(body):
    return prior.check(body,705,FILES)


def project(base,root):
    result=prior.aggregate(base,root,705,FILES)
    verify(result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
